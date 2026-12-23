"""What the model says of a picture, made into the subtitle's text.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The model is asked for the text and gives just that, but it is a chat model:
now and then it puts the answer in a code block, or a sentence before it. It
also writes ASCII punctuation in Chinese and Japanese, where a subtitle has
full-width marks.
"""

from __future__ import annotations

import re

_FENCE = re.compile(r'^\s*```[\w-]*[ \t]*\n(.*?)\n?\s*```\s*$', re.S)
_LEAD = re.compile(r'^\s*(?:the |all )?(?:text|image|picture|subtitle)\b[^\n:]{0,60}'
                   r'\b(?:reads|says|is|contains|image|picture)\b[^\n:]{0,40}:\s*\n', re.I)
_NOTHING = re.compile(r'^\W*(?:there is no|there are no|no)\b[^\n]{0,40}\btext\b[^\n]{0,60}\b(?:image|picture)\b[^\n]*$', re.I)
_SPACES = re.compile(r'[ \t\u00a0]{2,}')

_KANJI = r'[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uff00-\uffef\u3001-\u3003]'   # not Hangul: Korean uses ASCII marks
_MARKS = {'?': '？', '!': '！', ',': '，', ':': '：', ';': '；', '(': '（', ')': '）'}
_ASCII_MARK = re.compile(rf'(?<={_KANJI})[?!,:;)]|[(](?={_KANJI})')


def clean(answer: str) -> str:
    """The subtitle's lines, without what the model added around them."""
    text = answer.replace('\r\n', '\n').strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    text = _LEAD.sub('', text, count=1)
    if _NOTHING.match(text):
        return ''
    text = _ASCII_MARK.sub(lambda mark: _MARKS[mark.group(0)], text)
    lines = (_SPACES.sub(' ', line).strip() for line in text.split('\n'))
    return '\n'.join(line for line in lines if line)
