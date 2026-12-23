"""The ocr.recognize handler, with a stand-in for the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from visionpsy2_addon import engine, models, spec

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'tests' / 'data'
PICTURES = [{'id': str(i), 'path': str(path)} for i, path in enumerate(sorted(DATA.glob('*.pgm'))[:3])]


def _terminal(frames):
    terminal = [f for f in frames if f.get('type') in ('result', 'error')]
    assert len(terminal) == 1 and frames[-1] is terminal[0], frames
    return terminal[0]


def test_every_picture_gets_its_text_in_order(run, monkeypatch):
    monkeypatch.setenv('VISIONPSY2_EFFORT', 'fast')
    run.fake.answers = [('One', 0.98), ('Two\nlines', 0.9), ('Three', 0.4)]
    frames = run({'images': PICTURES, 'language': 'pt-br', 'options': {}})
    data = _terminal(frames)['data']
    assert data['texts'] == ['One', 'Two\nlines', 'Three'] and data['confidences'] == [0.98, 0.9, 0.4]
    partials = [f['data'] for f in frames if f['type'] == 'partial']
    assert [(p['index'], p['text'], p['confidence']) for p in partials] == [
        (0, 'One', 0.98), (1, 'Two\nlines', 0.9), (2, 'Three', 0.4)]
    values = [f['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values) and values[-1] == 1.0
    assert all(png.startswith(b'\x89PNG') and prompt == spec.prompt('pt') for png, prompt in run.fake.calls)


ONE_LINE = {'images': [str(DATA / 'de_pgs.pgm')]}
TWO_LINES = {'images': [str(DATA / 'en_dvd.pgm')]}


def test_a_doubtful_picture_is_looked_at_again_enlarged(run):
    run.fake.answers = [('Vamos às très.', 0.9, 0.61), ('Vamos às três.', 0.95, 0.8)]
    data = _terminal(run(ONE_LINE))['data']
    assert data['texts'] == ['Vamos às três.'] and data['confidences'] == [0.95]
    widths = [int.from_bytes(png[16:20], 'big') for png, _prompt in run.fake.calls]
    assert len(widths) == 2 and widths[1] > widths[0]


def test_the_surer_reading_is_kept_and_a_sure_one_is_enough(run):
    run.fake.answers = [('Right', 0.9, 0.5), ('Wrong', 0.7, 0.3)]
    assert _terminal(run(ONE_LINE))['data']['texts'] == ['Right']
    run.fake.calls.clear()
    run.fake.answers = [('Sure', 0.98, 0.9)]
    assert _terminal(run(ONE_LINE))['data']['texts'] == ['Sure'] and len(run.fake.calls) == 1


def test_a_reading_with_a_line_missing_is_tried_again(run):
    run.fake.answers = [('- One - Two', 0.99, 0.9), ('- One\n- Two', 0.9, 0.8)]
    assert _terminal(run(TWO_LINES))['data']['texts'] == ['- One\n- Two']


def test_fast_looks_once_and_careful_only_enlarged(run, monkeypatch):
    for effort in ('fast', 'careful'):
        monkeypatch.setenv('VISIONPSY2_EFFORT', effort)
        run.fake.calls.clear()
        run.fake.answers = [('Once', 0.5, 0.1)]
        assert _terminal(run(ONE_LINE))['data']['texts'] == ['Once'] and len(run.fake.calls) == 1, effort


def test_the_language_is_a_hint(run):
    for tag, words in (('pt-br', 'the Portuguese text'), ('fre', 'the French text'), ('cmn-hans-cn', 'the Chinese text'),
                       ('iw', 'the Hebrew text'), ('', 'all the text'), (None, 'all the text'), ('xx', 'all the text')):
        run({'images': PICTURES[:1], 'language': tag})
        assert words in run.fake.calls[-1][1], tag


def test_a_picture_that_cannot_be_read_does_not_stop_the_others(run, tmp_path):
    broken = tmp_path / 'broken.pgm'
    broken.write_bytes(b'P5\n10 10\n255\nshort')
    images = [str(tmp_path / 'missing.pgm'), str(broken), PICTURES[0]['path']]
    data = _terminal(run({'images': images}))['data']
    assert data['texts'] == ['', '', 'text\nmore'] and data['confidences'] == [0.0, 0.0, 0.99]


def test_a_blank_picture_is_not_shown_to_the_model(run, tmp_path):
    blank = tmp_path / 'blank.pgm'
    blank.write_bytes(b'P5\n40 20\n255\n' + b'\xff' * 800)
    data = _terminal(run({'images': [str(blank)]}))['data']
    assert data['texts'] == [''] and data['confidences'] == [0.0] and not run.fake.calls


def test_no_pictures_and_bad_params(run):
    assert _terminal(run({'images': []}))['data']['texts'] == []
    assert run.fake.threads == []   # nothing to read: no server
    for params in ({}, {'images': 'a.pgm'}, {'images': [{'id': '0'}]}, {'images': [None]}):
        assert _terminal(run(params))['code'] == 'bad_params'


def test_threads_reach_the_engine(run, monkeypatch):
    monkeypatch.setenv('VISIONPSY2_THREADS', '3')
    run({'images': PICTURES})
    assert run.fake.threads == [3]


def test_cancelling_before_and_during(run):
    assert _terminal(run({'images': PICTURES}, cancelled=True))['code'] == 'cancelled' and not run.fake.calls
    run.fake.on_read = lambda: run.state.cancel.set()
    frames = run({'images': PICTURES})
    assert _terminal(frames)['code'] == 'cancelled' and len(run.fake.calls) == 1


def test_engine_and_download_failures_are_reported(run, monkeypatch):
    run.fake.answers = [engine.EngineError('llama-server stopped (exit 1)')]
    error = _terminal(run({'images': PICTURES}))
    assert error['code'] == 'internal' and 'stopped' in error['message'] and error['retryable'] is True

    def offline(*args):
        raise models.DownloadError('no route to host')
    monkeypatch.setattr(models, 'present', lambda model: False)
    monkeypatch.setattr(models, 'ensure', offline)
    error = _terminal(run({'images': PICTURES}))
    assert error['code'] == 'network' and error['retryable'] is True


def test_the_download_shows_its_progress(run, monkeypatch):
    def ensure(model, progress, cancel):
        for part in range(5):
            progress(model.size * part // 4, model.size)
        return models.paths(model)
    monkeypatch.setattr(models, 'present', lambda model: False)
    monkeypatch.setattr(models, 'ensure', ensure)
    frames = run({'images': PICTURES})
    values = [f['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values) and _terminal(frames)['type'] == 'result'
    assert any('Downloading' in f['message'] for f in frames if f['type'] == 'progress')


def test_the_process_says_hello_and_leaves_on_shutdown():
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.Popen([sys.executable, '-m', 'visionpsy2_addon'], cwd=REPO, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hello = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"ready","host":"test"}\n')
        proc.stdin.write(b'{"id":"x","type":"asr.transcribe","params":{}}\n')
        proc.stdin.flush()
        error = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"shutdown"}\n')
        proc.stdin.flush()
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill()
    assert hello['type'] == 'hello' and hello['addon'] == 'visionpsy2'
    assert hello['capabilities'][0]['task'] == 'ocr.recognize'
    assert hello['capabilities'][0]['languages'] == list(spec.LANGUAGES)
    assert error['code'] == 'bad_params'
