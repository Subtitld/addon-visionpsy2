"""The frozen binary, unpacked from its release archive the way Subtitld installs it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

$VISIONPSY2_TEST_BINARY names the binary; without it these tests skip. The
release workflow sets it on every platform. The archive is unpacked as
Subtitld does it (no permission bits but the add-on's own), and its
llama-server must still start. The model is downloaded by the add-on, or
taken from $VISIONPSY2_MODEL_DIR, and reads the pictures in tests/data.

    VISIONPSY2_TEST_BINARY=... pytest tests/test_installed.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

import pytest

BINARY = os.environ.get('VISIONPSY2_TEST_BINARY', '')
DATA = Path(__file__).resolve().parent / 'data'
EXPECTED = json.loads((DATA / 'expected.json').read_text(encoding='utf-8'))
pytestmark = pytest.mark.skipif(not BINARY, reason='VISIONPSY2_TEST_BINARY is not set')


class Addon:
    """The binary on the protocol, with a watchdog so a hang fails instead of stalling CI."""

    def __init__(self, tmp_path: Path, timeout: float):
        env = dict(os.environ, SUBTITLD_TEMP_DIR=str(tmp_path))
        self.proc = subprocess.Popen([BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env)
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.start()

    def send(self, frame: dict) -> None:
        self.proc.stdin.write((json.dumps(frame) + '\n').encode())
        self.proc.stdin.flush()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        assert line, 'the add-on closed its output (crashed or timed out)'
        return json.loads(line)

    def until_terminal(self, req_id: str, on_progress=None) -> dict:
        while True:
            frame = self.read()
            if frame.get('id') != req_id:
                continue
            if frame['type'] in ('result', 'error'):
                return frame
            if on_progress is not None:
                on_progress(frame)

    def close(self) -> int:
        try:
            self.send({'type': 'shutdown'})
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=15)
        finally:
            self.timer.cancel()
            self.proc.kill()


def test_version():
    out = subprocess.run([BINARY, '--version'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith('visionpsy2-addon ')


def _images(names):
    return [{'id': str(i), 'path': str(DATA / f'{name}.pgm')} for i, name in enumerate(names)]


def test_handshake_and_refusals(tmp_path):
    addon = Addon(tmp_path, timeout=120)
    try:
        hello = addon.read()
        assert hello['type'] == 'hello' and hello['addon'] == 'visionpsy2'
        addon.send({'type': 'ready', 'host': 'test'})
        addon.send({'id': 'a', 'type': 'ocr.recognize', 'params': {'images': 'nope'}})
        assert addon.until_terminal('a')['code'] == 'bad_params'
    finally:
        assert addon.close() == 0


def test_reads_the_pictures(tmp_path):
    """Every script, in one request, in order: nearly every letter right, and the lines kept."""
    names = list(EXPECTED)
    addon = Addon(tmp_path, timeout=1500)
    partials = []
    try:
        addon.read()
        addon.send({'id': 'a', 'type': 'ocr.recognize',
                    'params': {'images': _images(names), 'language': '', 'options': {}}})
        result = addon.until_terminal('a', lambda f: partials.append(f) if f['type'] == 'partial' else None)
    finally:
        assert addon.close() == 0
    assert result['type'] == 'result', result
    texts, confidences = result['data']['texts'], result['data']['confidences']
    assert [p['data']['index'] for p in partials] == list(range(len(names))) and len(texts) == len(names)
    alike = {name: SequenceMatcher(None, EXPECTED[name]['text'], text, autojunk=False).ratio()
             for name, text in zip(names, texts)}
    report = {name: (round(alike[name], 3), confidence, text)
              for name, text, confidence in zip(names, texts, confidences)}
    print(report)
    assert texts[names.index('en_two_lines')] == EXPECTED['en_two_lines']['text'], report
    assert min(alike.values()) > 0.8 and sum(alike.values()) / len(alike) > 0.97, report
    assert all(0.6 < confidence <= 1 for confidence in confidences), report


def test_self_test_reads_its_picture():
    """After test_reads_the_pictures, so the model is on this machine."""
    out = subprocess.run([BINARY, '--self-test'], capture_output=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.decode('utf-8').strip().splitlines()[-1])
    assert report['ok'] is True and report['runtime'].startswith('llama.cpp ') and 'version' in report['server']
    assert report['text'], 'the model was not found, so nothing was read'


def test_no_server_is_left_running_after_shutdown(tmp_path):
    addon = Addon(tmp_path, timeout=300)
    try:
        addon.read()
        addon.send({'id': 'a', 'type': 'ocr.recognize', 'params': {'images': _images(['en_dvd'])}})
        assert addon.until_terminal('a')['type'] == 'result'
    finally:
        assert addon.close() == 0
    # The server's own path: under _internal/ in the frozen bundles, app/ on Haiku.
    server = str(next(Path(BINARY).parent.rglob('llama-server')).resolve()) if os.name != 'nt' else ''
    haiku = sys.platform.startswith('haiku')
    for _ in range(30):
        if os.name == 'nt':
            running = 'llama-server.exe' in subprocess.run(['tasklist'], capture_output=True, text=True).stdout
        else:
            # Haiku's ps has no -e/-o, and lists every team's command line by itself.
            listing = subprocess.run(['ps'] if haiku else ['ps', '-eo', 'args'],
                                     capture_output=True, text=True, check=True).stdout
            assert 'ps' in listing
            running = server in listing or (haiku and 'llama-server' in listing)
        if not running:
            break
        time.sleep(0.2)
    assert not running, 'llama-server outlived the add-on'
