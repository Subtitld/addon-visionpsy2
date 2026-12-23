"""Pictures, answers and the model cache, without the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import http.server
import json
import struct
import threading
import zlib
from pathlib import Path

import pytest

from visionpsy2_addon import images, models, reading, spec

DATA = Path(__file__).resolve().parent / 'data'


def pgm(width, height, pixels, maxval=255):
    return b'P5\n# a comment\n%d %d\n%d\n' % (width, height, maxval) + bytes(pixels)


def test_pgm_reading_and_refusals():
    image = images.read_pgm(pgm(3, 2, [0, 15, 7, 1, 2, 3], maxval=15))
    assert (image.width, image.height) == (3, 2) and list(image.row(0)) == [0, 255, 119]
    for data in (b'P2\n1 1\n255\n0', pgm(3, 2, [0]), b'P5\n0 4\n255\n', b'P5\nx y\n255\n', b'P5\n4 4\n65535\n' + bytes(32), b'P5'):
        with pytest.raises(images.ImageError):
            images.read_pgm(data)


def test_png_holds_the_same_pixels():
    image = images.read_pgm((DATA / 'en_dvd.pgm').read_bytes())
    data = images.png(image)
    assert data[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', data[16:24]) == (image.width, image.height)
    start = data.index(b'IDAT')
    size = struct.unpack('>I', data[start - 4:start])[0]
    rows = zlib.decompress(data[start + 4:start + 4 + size])
    assert b''.join(rows[y * (image.width + 1) + 1:(y + 1) * (image.width + 1)] for y in range(image.height)) == image.pixels


def test_small_letters_are_enlarged_and_big_ones_left():
    small = images.read_pgm((DATA / 'en_dvd.pgm').read_bytes())
    big = images.read_pgm((DATA / 'en_two_lines.pgm').read_bytes())
    assert images.for_model(small).width in (2 * small.width, 3 * small.width)
    assert images.for_model(big) == big
    assert images.for_model(big, images.LARGE_LINE_HEIGHT).width == 2 * big.width
    assert images.for_model(small, images.LARGE_LINE_HEIGHT).width > images.for_model(small).width
    inverted = images.Gray(small.width, small.height, bytes(255 - v for v in small.pixels))
    assert images.line_height(inverted) == images.line_height(small)
    huge = images.Gray(4000, 600, (b'\xff' * 3999 + b'\0') + b'\xff' * (4000 * 599))
    assert images.for_model(huge).width == 4000


def test_lines_are_counted():
    expected = json.loads((DATA / 'expected.json').read_text(encoding='utf-8'))
    for name, entry in expected.items():
        picture = images.read_pgm((DATA / f'{name}.pgm').read_bytes())
        assert images.line_count(picture) == entry['text'].count('\n') + 1, name


def test_blank_pictures():
    assert images.is_blank(images.Gray(4, 4, b'\xff' * 16)) and images.is_blank(images.Gray(4, 4, b'\0' * 16))
    assert not images.is_blank(images.Gray(4, 4, b'\xff' * 15 + b'\0'))


@pytest.mark.parametrize('answer, text', [
    ('Where were you?', 'Where were you?'),
    ('  One  line \r\n\n Two ', 'One line\nTwo'),
    ('```\nHello there.\nBye.\n```', 'Hello there.\nBye.'),
    ('The text in the image reads:\n\nHello there.', 'Hello there.'),
    ('There is no text in the image.', ''),
    # Subtitles that look like the model's own words stay.
    ('The text says: run!', 'The text says: run!'),
    ('No, there is no text in here.', 'No, there is no text in here.'),
    ('- No!\n- Yes.', '- No!\n- Yes.'),
    ('你昨天晚上去哪儿了?', '你昨天晚上去哪儿了？'),
    ('快点!\n(笑)', '快点！\n（笑）'),
    ('지금 당장 떠나야 해?', '지금 당장 떠나야 해?'),
    ('Room 7: 3?', 'Room 7: 3?'),
    ('', ''),
])
def test_answers_become_subtitles(answer, text):
    assert reading.clean(answer) == text


# ---- the model cache, against a local server ------------------------------

@pytest.fixture
def served(monkeypatch, tmp_path):
    """A model of two small files on a local mirror; `served.ranges` is what was asked for."""
    contents = {'weights.gguf': bytes(range(256)) * 9000, 'mmproj.gguf': b'projector' * 1000}
    ranges = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = contents[self.path.rsplit('/', 1)[-1]]
            asked = self.headers.get('Range')
            ranges.append(asked)
            start = int(asked[6:-1]) if asked else 0
            self.send_response(206 if asked else 200)
            self.send_header('Content-Length', str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('HF_ENDPOINT', f'http://127.0.0.1:{server.server_port}')
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    monkeypatch.delenv('VISIONPSY2_MODEL_DIR', raising=False)
    files = [spec.File(name, len(body), hashlib.sha256(body).hexdigest()) for name, body in contents.items()]
    model = spec.Model('test', 'Test', 'a/b', 'rev', *files)
    model_and = type('Served', (), {'model': model, 'contents': contents, 'ranges': ranges})
    yield model_and
    server.shutdown()


def test_download_check_and_resume(served):
    model = served.model
    seen = []
    assert not models.present(model)
    part = models.paths(model)[0].with_name('weights.gguf.part')
    part.parent.mkdir(parents=True)
    part.write_bytes(served.contents['weights.gguf'][:1000])
    found = models.ensure(model, lambda done, total: seen.append((done, total)), lambda: False)
    assert [p.read_bytes() for p in found] == list(served.contents.values())
    assert served.ranges == ['bytes=1000-', None]
    assert seen == sorted(seen) and seen[-1] == (model.size, model.size)
    assert models.present(model)
    models.ensure(model, None, None)
    assert len(served.ranges) == 2   # nothing fetched again


def test_a_damaged_file_is_refused(served):
    served.contents['mmproj.gguf'] = b'x' * len(served.contents['mmproj.gguf'])
    with pytest.raises(models.DownloadError, match='sha256'):
        models.ensure(served.model, lambda *_: None, lambda: False)
    assert not models.present(served.model) and not models.paths(served.model)[1].exists()


def test_cancelling_keeps_the_part(served):
    with pytest.raises(models.Cancelled):
        models.ensure(served.model, lambda *_: None, lambda: True)
    assert models.paths(served.model)[0].with_name('weights.gguf.part').exists()


def test_a_folder_of_ones_own(served, monkeypatch, tmp_path):
    monkeypatch.setenv('VISIONPSY2_MODEL_DIR', str(tmp_path / 'mine'))
    with pytest.raises(models.DownloadError, match='VISIONPSY2_MODEL_DIR'):
        models.ensure(served.model, lambda *_: None, lambda: False)
    (tmp_path / 'mine').mkdir()
    for name, body in served.contents.items():
        (tmp_path / 'mine' / name).write_bytes(body)
    assert models.present(served.model) and not served.ranges
