"""Shared fixtures: the request handler with a stand-in for the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionpsy2_addon import __main__ as addon  # noqa: E402
from visionpsy2_addon import engine, models  # noqa: E402

DATA = Path(__file__).resolve().parent / 'data'


class FakeModel:
    """Answers each picture with the next of `answers`."""

    def __init__(self):
        self.answers: list = []
        self.calls: list = []
        self.threads: list[int] = []
        self.on_read = lambda: None

    def start(self, files, threads=0):
        self.threads.append(threads)

    def read(self, files, png, prompt, threads=0):
        self.calls.append((png, prompt))
        answer = self.answers[len(self.calls) - 1] if self.answers else ('text\nmore', 0.99)
        self.on_read()
        if isinstance(answer, Exception):
            raise answer
        return (*answer, answer[1]) if len(answer) == 2 else answer


@pytest.fixture
def run(monkeypatch):
    """run(params) -> frames: one ocr.recognize request through the handler; run.fake is the model."""
    frames: list[dict] = []
    fake = FakeModel()
    monkeypatch.setattr(addon, '_emit', frames.append)
    monkeypatch.setattr(engine, 'start', fake.start)
    monkeypatch.setattr(engine, 'read', fake.read)
    monkeypatch.setattr(models, 'present', lambda model: True)
    monkeypatch.delenv('VISIONPSY2_THREADS', raising=False)
    monkeypatch.delenv('VISIONPSY2_EFFORT', raising=False)

    def _run(params: dict, cancelled: bool = False):
        state = addon._Request('req-1')
        if cancelled:
            state.cancel.set()
        _run.state = state
        frames.clear()
        addon._handle_recognize(state, params)
        return list(frames)
    _run.fake = fake
    return _run
