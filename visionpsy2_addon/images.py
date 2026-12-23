"""Subtitle pictures as VisionPsy2 is shown them, with the standard library only.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The host sends each subtitle as an 8-bit grayscale PGM (binary, `P5`): dark
text on a light background. The model takes the whole picture, all its lines
at once, so that a word is read in its sentence. A small picture (a DVD's) is
enlarged first: the model sees a picture in 32-pixel squares, and small
letters and accents would be lost in them. The picture goes to llama-server as a PNG.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

INK = 128          # a pixel darker than this is text
LINE_HEIGHT = 80   # pixels a line of text is enlarged to, about: below that, accents are misread
MAX_SCALE = 4
MAX_PIXELS = 4_000_000


@dataclass
class Gray:
    width: int
    height: int
    pixels: bytes  # row after row, one byte per pixel

    def row(self, y: int) -> bytes:
        return self.pixels[y * self.width:(y + 1) * self.width]


class ImageError(ValueError):
    """Not a picture the add-on can read."""


def _tokens(data: bytes, count: int) -> tuple[list[bytes], int]:
    """The first `count` header fields of a PNM file, skipping comments, and
    the offset just past the single whitespace that ends the header."""
    fields: list[bytes] = []
    i = 0
    while len(fields) < count:
        while i < len(data) and data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            while i < len(data) and data[i:i + 1] not in (b'\n', b'\r'):
                i += 1
            continue
        start = i
        while i < len(data) and not data[i:i + 1].isspace():
            i += 1
        if start == i:
            raise ImageError('truncated header')
        fields.append(data[start:i])
    return fields, i + 1


def read_pgm(data: bytes) -> Gray:
    """A binary 8-bit PGM."""
    if data[:2] != b'P5':
        raise ImageError('not a binary PGM (P5)')
    (_, width, height, maxval), offset = _tokens(data, 4)
    try:
        width, height, maxval = int(width), int(height), int(maxval)
    except ValueError:
        raise ImageError('bad PGM header') from None
    if width <= 0 or height <= 0 or not 0 < maxval < 256:
        raise ImageError(f'unsupported PGM: {width}x{height}, maxval {maxval}')
    pixels = data[offset:offset + width * height]
    if len(pixels) != width * height:
        raise ImageError('truncated PGM')
    if maxval != 255:
        pixels = pixels.translate(bytes(min(255, round(v * 255 / maxval)) for v in range(256)))
    return Gray(width, height, pixels)


def is_blank(image: Gray) -> bool:
    """No ink at all: the model would make something up."""
    return min(image.pixels) >= INK or max(image.pixels) < INK


def line_height(image: Gray) -> int:
    """The tallest run of rows with ink, dark or light, whichever the text is: about one line of text."""
    edge = sorted(image.row(0) + image.row(image.height - 1))
    dark_text = edge[len(edge) // 2] >= INK
    tallest = run = 0
    for y in range(image.height):
        row = image.row(y)
        run = run + 1 if (min(row) < INK if dark_text else max(row) >= INK) else 0
        tallest = max(tallest, run)
    return tallest or image.height


def enlarge(image: Gray, factor: int) -> Gray:
    """Nearest-neighbour enlargement by a whole factor, at C speed."""
    if factor == 1:
        return image
    width = image.width * factor
    out = bytearray()
    for y in range(image.height):
        row = image.row(y)
        wide = bytearray(width)
        for k in range(factor):
            wide[k::factor] = row
        out += bytes(wide) * factor
    return Gray(width, image.height * factor, bytes(out))


def for_model(image: Gray) -> Gray:
    """The picture with its letters big enough for the model."""
    factor = max(1, min(MAX_SCALE, round(LINE_HEIGHT / line_height(image))))
    while factor > 1 and image.width * image.height * factor * factor > MAX_PIXELS:
        factor -= 1
    return enlarge(image, factor)


def png(image: Gray) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))
    rows = b''.join(b'\0' + image.row(y) for y in range(image.height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', image.width, image.height, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows, 1)) + chunk(b'IEND', b''))
