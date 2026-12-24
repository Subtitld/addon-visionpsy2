"""VisionPsy2 for the add-on: llama.cpp's server, started once, spoken to over HTTP.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Runtime
-------
VisionPsy2 (Tether AI Research, Apache-2.0) runs in llama.cpp (MIT), with its
vision projector in a second GGUF file. tools/build_native.py builds llama.cpp's server, `llama-server`, for the CPU only; it is in
build/assets/llama/ from source and `llama/` inside the frozen bundle. On
Windows there are two: one for any x86-64 processor, and llama/avx2/ for one
with AVX2, which is picked when the processor has it.

The server
----------
The first picture starts `llama-server` on 127.0.0.1, on a free port, with the
chosen model, and waits for it to answer; every picture after that is one
request to its `/v1/chat/completions` endpoint, which applies the model's
own chat template. A different model in the options restarts it. The server
is stopped when the add-on exits; on Linux it also dies with the add-on (the
parent-death signal), and on Windows with the job object it is assigned to,
so a crashed add-on does not leave it running.
"""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import spec

log = logging.getLogger('visionpsy2_addon.engine')

_PACKAGE = Path(__file__).resolve().parent

SERVER = 'llama-server.exe' if sys.platform == 'win32' else 'llama-server'

# Loading the model from a slow disk takes a while.
START_TIMEOUT_SEC = 300
REQUEST_TIMEOUT_SEC = 600
# Token generation is bound by memory: past eight threads it rarely gets faster.
MAX_THREADS = 8


class EngineError(Exception):
    """The server could not be started, or failed a picture."""


class Cancelled(Exception):
    """The request was cancelled."""


def assets_dir() -> Path:
    """Where llama/ is: $VISIONPSY2_ASSETS, the frozen bundle's, or build/assets/."""
    override = (os.environ.get('VISIONPSY2_ASSETS') or '').strip()
    if override:
        return Path(os.path.expanduser(override))
    if getattr(sys, 'frozen', False):
        return Path(getattr(sys, '_MEIPASS', Path(sys.executable).parent))
    return _PACKAGE.parent / 'build' / 'assets'


def _has_avx2() -> bool:
    """Windows: whether the processor runs AVX2 (PF_AVX2_INSTRUCTIONS_AVAILABLE)."""
    try:
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    except (AttributeError, OSError):
        return False


def server_path() -> Path:
    folder = assets_dir() / 'llama'
    if sys.platform == 'win32' and (folder / 'avx2' / SERVER).is_file() and _has_avx2():
        return folder / 'avx2' / SERVER
    return folder / SERVER


def default_threads() -> int:
    """One per physical core, roughly: half the logical processors, from 1 to MAX_THREADS."""
    return max(1, min(MAX_THREADS, (os.cpu_count() or 2) // 2))


def probe() -> str:
    """The server's own version line: proof that it and its libraries load here."""
    binary = server_path()
    if not binary.is_file():
        raise EngineError(f'not installed completely: {binary} missing')
    make_executable(binary)
    done = subprocess.run([str(binary), '--version'], capture_output=True, text=True, timeout=60,
                          env=_child_env(), cwd=str(binary.parent), errors='replace')
    if done.returncode != 0:
        raise EngineError(f'llama-server does not run here (exit {done.returncode}): {done.stderr.strip()[-300:]}')
    lines = [line for line in (done.stdout + done.stderr).splitlines() if 'version' in line]
    return lines[0].strip() if lines else 'unknown'


def make_executable(binary: Path) -> None:
    """Subtitld unpacks an add-on without permission bits and marks only the
    add-on's own executable as one; the server needs the same."""
    if sys.platform != 'win32' and not os.access(binary, os.X_OK):
        try:
            os.chmod(binary, binary.stat().st_mode | 0o755)
        except OSError as exc:
            raise EngineError(f'{binary} is not executable and could not be made so: {exc}') from exc


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _child_env() -> dict:
    """Our environment, without the frozen bootloader's library path (the server finds its own)."""
    env = dict(os.environ)
    if getattr(sys, 'frozen', False) and sys.platform.startswith('linux'):
        original = env.get('LD_LIBRARY_PATH_ORIG')
        if original is not None:
            env['LD_LIBRARY_PATH'] = original
        else:
            env.pop('LD_LIBRARY_PATH', None)
    return env


def _die_with_parent() -> None:
    """Linux: have the kernel send the server SIGTERM when the add-on goes away.

    The signal comes when the *thread* that started the server ends, not the
    process: so the server is started from _Launcher's thread, which lives as
    long as the add-on, never from a request's worker thread.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
    except (OSError, AttributeError):
        pass


class _WindowsJob:
    """A job object that kills the processes in it when the add-on's last handle to it closes."""

    def __init__(self):
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)

        class _Basic(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                        ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                        ('SchedulingClass', wintypes.DWORD)]

        class _Io(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

        class _Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', _Basic), ('IoInfo', _Io),
                        ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                        ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel32 = kernel32
        self.handle = kernel32.CreateJobObjectW(None, None)
        info = _Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))

    def add(self, process: subprocess.Popen) -> None:
        self.kernel32.AssignProcessToJobObject(self.handle, int(process._handle))


class _Launcher:
    """One thread that lives as long as the add-on, and starts every server process."""

    def __init__(self):
        import queue
        self.requests: queue.Queue = queue.Queue()
        threading.Thread(target=self._serve, name='visionpsy2-launcher', daemon=True).start()

    def _serve(self) -> None:
        while True:
            args, kwargs, done = self.requests.get()
            try:
                done['process'] = subprocess.Popen(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 — handed back to the caller
                done['error'] = exc
            done['event'].set()

    def popen(self, *args, **kwargs) -> subprocess.Popen:
        done: dict = {'event': threading.Event()}
        self.requests.put((args, kwargs, done))
        done['event'].wait()
        if 'error' in done:
            raise done['error']
        return done['process']


_launcher: _Launcher | None = None


@dataclass
class Server:
    process: subprocess.Popen
    port: int
    threads: int
    log_path: Path
    files: tuple[Path, Path]

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.port}'


_server: Server | None = None
_server_lock = threading.Lock()
_job = None


def _log_tail(path: Path, lines: int = 8) -> str:
    try:
        return ' / '.join(path.read_text(encoding='utf-8', errors='replace').strip().splitlines()[-lines:])
    except OSError:
        return ''


def _get(url: str, timeout: float = 2.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def start(files: tuple[Path, Path], threads: int = 0) -> Server:
    """The running server with `files` (model, vision projector) loaded, started (or restarted) as needed."""
    global _server, _job
    threads = threads if threads > 0 else default_threads()
    with _server_lock:
        if _server is not None and _server.process.poll() is None:
            if _server.files == files and _server.threads == threads:
                return _server
            _stop_locked()
        binary = server_path()
        missing = [str(p) for p in (binary, *files) if not p.is_file()]
        if missing:
            raise EngineError(f'not installed completely: {", ".join(missing)} missing')
        make_executable(binary)
        port = _free_port()
        log_path = Path(tempfile.gettempdir()) / f'visionpsy2-server-{os.getpid()}.log'
        command = [str(binary), '-m', str(files[0]), '-mm', str(files[1]), '--host', '127.0.0.1',
                   '--port', str(port), '-t', str(threads), '-c', str(spec.CONTEXT), '-np', '1', '--jinja',
                   # Every picture is new: kept prompts would only fill the memory (up to 8 GB).
                   '--cache-ram', '0', '--ctx-checkpoints', '0',
                   '--no-webui', '--image-min-tokens', str(spec.IMAGE_MIN_TOKENS),
                   '--image-max-tokens', str(spec.IMAGE_MAX_TOKENS)]
        kwargs: dict = {}
        if sys.platform.startswith('linux'):
            kwargs['preexec_fn'] = _die_with_parent
        if sys.platform == 'win32':
            kwargs['creationflags'] = 0x08000000  # CREATE_NO_WINDOW
        log.info('starting %s with %s on port %d with %d threads', binary, files[0].name, port, threads)
        global _launcher
        if _launcher is None:
            _launcher = _Launcher()
        with log_path.open('wb') as log_file:
            process = _launcher.popen(command, stdin=subprocess.DEVNULL, stdout=log_file, stderr=log_file,
                                      env=_child_env(), cwd=str(binary.parent), **kwargs)
        if sys.platform == 'win32':
            try:
                if _job is None:
                    _job = _WindowsJob()
                _job.add(process)
            except OSError as exc:
                log.warning('could not tie the server to the add-on: %s', exc)
        started = time.monotonic()
        while time.monotonic() - started < START_TIMEOUT_SEC:
            if process.poll() is not None:
                raise EngineError(f'llama-server stopped as it started (exit {process.returncode}): '
                                  f'{_log_tail(log_path)}')
            try:
                if json.loads(_get(f'http://127.0.0.1:{port}/health')).get('status') == 'ok':
                    break
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.1)
        else:
            process.kill()
            raise EngineError(f'llama-server did not answer within {START_TIMEOUT_SEC} s: {_log_tail(log_path)}')
        log.info('llama-server ready in %.1fs', time.monotonic() - started)
        _server = Server(process=process, port=port, threads=threads, log_path=log_path, files=files)
        return _server


def _stop_locked() -> None:
    global _server
    server, _server = _server, None
    if server is None:
        return
    server.process.terminate()
    try:
        server.process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.process.kill()
    try:
        server.log_path.unlink()
    except OSError:
        pass


def stop() -> None:
    """Stop the server, if it runs."""
    with _server_lock:
        _stop_locked()


def read(files: tuple[Path, Path], png: bytes, prompt: str, threads: int = 0) -> tuple[str, float, float]:
    """What the model reads in the picture `png`, how sure it is of it, 0-1 (the
    geometric mean of its tokens' probabilities), and of its least sure token."""
    server = start(files, threads)
    picture = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    body = json.dumps({
        'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': picture}},
                                                  {'type': 'text', 'text': prompt}]}],
        'max_tokens': spec.MAX_TOKENS, 'temperature': 0, 'logprobs': True, 'stream': False,
        'chat_template_kwargs': {'enable_thinking': False},
    }).encode('utf-8')
    request = urllib.request.Request(f'{server.url}/v1/chat/completions', data=body,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SEC) as response:
            reply = json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', 'replace')[:300]
        raise EngineError(f'llama-server refused the picture (HTTP {exc.code}): {detail}') from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        if server.process.poll() is not None:
            raise EngineError(f'llama-server stopped (exit {server.process.returncode}): '
                              f'{_log_tail(server.log_path)}') from exc
        raise EngineError(f'llama-server did not answer: {exc}') from exc
    try:
        choice = reply['choices'][0]
        text = str(choice['message'].get('content') or '')
        tokens = (choice.get('logprobs') or {}).get('content') or []
        chances = [float(token['logprob']) for token in tokens]
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise EngineError(f'llama-server answered something unexpected: {str(reply)[:300]}') from exc
    confidence = math.exp(sum(chances) / len(chances)) if chances else 0.0
    least = math.exp(min(chances)) if chances else 0.0
    if choice.get('finish_reason') == 'length':
        # It went on and on: what it repeats is not in the picture.
        confidence = least = 0.0
    return text, confidence, least


def runtime_version() -> str:
    """llama.cpp's build, from native.json beside the runtime."""
    try:
        record = json.loads((assets_dir() / 'native.json').read_text(encoding='utf-8'))
        return record.get('runtime', 'llama.cpp')
    except (OSError, ValueError):
        return 'llama.cpp (unknown build)'
