"""VisionPsy2 OCR add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Reads the text of picture subtitles (DVD VobSub, Blu-ray PGS, DVB...) with
VisionPsy2, a small vision-language model (Apache-2.0), run by llama.cpp's
server (see engine.py), so Subtitld can open them as text. Serves
`ocr.recognize`. Subtitld decodes the pictures and keeps their times and
positions; the add-on only reads one picture per subtitle. One model reads
every script, so the subtitles' language need not be known. The model
downloads once, the first time it is needed; nothing else leaves the machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:visionpsy2]` and surfaces.

`ocr.recognize` params:
    images    [{"id", "path": "<file>.pgm"}, ...]  one per subtitle; 8-bit
              binary PGM, dark text on a light background (images.py)
    language  the subtitles' language, when known: "pt-br", "fre"... It is
              only a hint; '' or one the add-on does not know is fine
Frames: `progress`; one `partial` per picture as it is read,
{"index", "text", "confidence"}; then `result` {"texts": [...],
"confidences": [...], "engine", "model"}. A picture that cannot be read
gives ''.

Options (the host sets them from Configure as VISIONPSY2_<KEY>)
---------------------------------------------------------------
effort: fast (one look at each picture), balanced (a second, enlarged, when
in doubt) or careful (every picture enlarged). threads.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from visionpsy2_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from visionpsy2_addon import engine, images, models, reading, spec, tls

ADDON_VERSION = __version__

ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_NETWORK = 'network'

SELF_TEST_TEXT = "I told you not to come back here.\nWhy didn't you listen?"

log = logging.getLogger('visionpsy2_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code may write to
    fd 1 directly. Falls back to the
    Python-level swap if the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_partial(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'partial', 'data': data})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _env_number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        log.warning('%s=%r is not a number; using %s', name, raw, default)
        value = default
    return max(low, min(high, value))


def _options() -> dict:
    effort = _env('VISIONPSY2_EFFORT').lower()
    if effort not in spec.SECOND_LOOK_BELOW:
        effort = spec.DEFAULT_EFFORT
    return {'effort': effort, 'threads': int(_env_number('VISIONPSY2_THREADS', 0, 0, 64))}


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
_engine_lock = threading.Lock()   # one request at a time


class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None

    def check(self) -> None:
        if self.cancel.is_set():
            raise engine.Cancelled()


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _image_paths(params: dict) -> list[str]:
    raw = params.get('images')
    if not isinstance(raw, list):
        raise _AddonError(ERR_BAD_PARAMS, 'images must be a list')
    found = []
    for item in raw:
        path = item.get('path') if isinstance(item, dict) else item
        if not isinstance(path, str) or not path:
            raise _AddonError(ERR_BAD_PARAMS, 'every image needs a path')
        found.append(path)
    return found


def read_picture(files: tuple[Path, Path], path: str, prompt: str, threads: int, effort: str) -> tuple[str, float]:
    """One subtitle picture's text and the model's confidence in it, 0-1.

    In doubt, the picture is looked at again, enlarged, and the reading with
    all its lines, or else the surer one, is kept.
    """
    picture = images.read_pgm(Path(path).read_bytes())
    if images.is_blank(picture):
        return '', 0.0
    below = spec.SECOND_LOOK_BELOW[effort]
    lines = images.line_count(picture)
    readings = []
    heights = {'fast': (images.LINE_HEIGHT,), 'careful': (images.LARGE_LINE_HEIGHT,)}.get(
        effort, (images.LINE_HEIGHT, images.LARGE_LINE_HEIGHT))
    shown = None
    for height in heights:
        enlarged = images.for_model(picture, height)
        if enlarged.width == shown:
            break   # as big as it gets already
        shown = enlarged.width
        answer, confidence, least = engine.read(files, images.png(enlarged), prompt, threads)
        text = reading.clean(answer)
        complete = text.count('\n') + 1 >= lines
        readings.append((bool(text) and complete, confidence if text else 0.0, text))
        if text and complete and least >= below:
            break
    _complete, confidence, text = max(readings, key=lambda found: found[:2])
    return text, confidence


def _handle_recognize(state: _Request, params: dict) -> None:
    req_id = state.req_id
    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        paths = _image_paths(params)
        options = _options()
        prompt = spec.prompt(params.get('language'))
        model = spec.BY_ID[spec.DEFAULT_MODEL]
        texts: list[str] = []
        confidences: list[float] = []
        unreadable = 0
        with _engine_lock:
            state.check()
            start = 0.0
            if paths and not models.present(model):
                start = 0.3   # the download is a good part of the wait
                message = f'Downloading {model.display_name} ({model.size / 1e6:.0f} MB)...'
                shown = [-1]

                def downloading(done: int, total: int) -> None:
                    percent = 100 * done // max(1, total)
                    if percent != shown[0]:
                        shown[0] = percent
                        _emit_progress(req_id, start * done / max(1, total), message)

                downloading(0, model.size)
                files = models.ensure(model, downloading, state.cancel.is_set)
            else:
                files = models.paths(model)
            if paths:
                state.check()
                _emit_progress(req_id, start, 'Loading the model...')
                engine.start(files, options['threads'])
            started = time.monotonic()
            for index, path in enumerate(paths):
                state.check()
                try:
                    text, confidence = read_picture(files, path, prompt, options['threads'], options['effort'])
                except (OSError, images.ImageError) as exc:
                    log.warning('recognize %s: unreadable picture %s: %s', req_id, path, exc)
                    text, confidence = '', 0.0
                    unreadable += 1
                state.check()
                confidence = round(confidence, 3)
                texts.append(text)
                confidences.append(confidence)
                _emit_partial(req_id, {'index': index, 'text': text, 'confidence': confidence})
                _emit_progress(req_id, start + (1.0 - start) * (index + 1) / len(paths), 'Reading the subtitles...')
        log.info('recognize %s: %d picture(s) in %.1fs, %d unreadable', req_id, len(paths),
                 time.monotonic() - started, unreadable)
        outcome = ('result', {'texts': texts, 'confidences': confidences, 'model': model.id,
                              'engine': engine.runtime_version()})
    except (engine.Cancelled, models.Cancelled):
        log.info('recognize %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except _AddonError as exc:
        log.warning('recognize %s failed: [%s] %s', req_id, exc.code, exc.message)
        outcome = ('error', exc.code, exc.message, exc.retryable)
    except models.DownloadError as exc:
        log.warning('recognize %s: %s', req_id, exc)
        outcome = ('error', ERR_NETWORK, f'The model could not be downloaded: {exc}', True)
    except engine.EngineError as exc:
        log.warning('recognize %s failed: %s', req_id, exc)
        outcome = ('error', ERR_INTERNAL, str(exc), True)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('recognize %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'visionpsy2-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'ocr.recognize',
            'languages': list(spec.LANGUAGES),
            'image_formats': ['pgm'],
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'ocr.recognize':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('ocr.recognize without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_recognize, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """The bundled server runs, on this processor, and its version is the one that was built.

    The model is not part of the bundle: with it on this machine, a picture is read too.
    """
    import ssl
    report: dict = {'ok': True, 'version': ADDON_VERSION, 'runtime': engine.runtime_version(),
                    'openssl': ssl.OPENSSL_VERSION, 'server': engine.probe(), 'text': None}
    model = spec.BY_ID[spec.DEFAULT_MODEL]
    if models.present(model):
        try:
            # Beside images.py: frozen, this file is outside the package.
            picture = Path(images.__file__).resolve().parent / 'selftest.pgm'
            report['text'], confidence = read_picture(models.paths(model), str(picture), spec.prompt('en'), 0,
                                                      spec.DEFAULT_EFFORT)
            report['confidence'] = round(confidence, 3)
            report['ok'] = report['text'] == SELF_TEST_TEXT
        finally:
            engine.stop()
    print(json.dumps(report, ensure_ascii=False), file=sys.__stdout__, flush=True)
    return 0 if report['ok'] else 1


def _on_terminate(signum, _frame):
    engine.stop()
    sys.exit(128 + signum)


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'visionpsy2-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('VISIONPSY2_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('visionpsy2-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())
    try:
        signal.signal(signal.SIGTERM, _on_terminate)
    except (ValueError, OSError):
        pass

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        _stop_workers()
        engine.stop()
    return rc


if __name__ == '__main__':
    sys.exit(main())
