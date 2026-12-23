"""The models, the question they are asked, and the numbers both are run with.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class File:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Model:
    id: str
    display_name: str
    repo: str
    revision: str
    weights: File
    projector: File

    @property
    def files(self) -> tuple[File, File]:
        return self.weights, self.projector

    @property
    def size(self) -> int:
        return self.weights.size + self.projector.size


MODELS = (
    Model('850m', 'VisionPsy2 850M',
          'qvac/VisionPsy2-850M-GGUF', 'b5bc085688ccfa7000829ebfdc23dee970940b05',
          File('VisionPsy2-850M-q4_k_m-imat.gguf', 463741120,
               '099b4eb34a15721bcc30f0213b8e46de86b2a7a4408b9d3c27cb1770233b4c46'),
          File('mmproj-VisionPsy2-850M-q8.gguf', 113564288,
               'fb80f1cd24bc14b359cc19e5507bcd27b002b52bf82efe9e2810fed435cbc5d8')),
)
BY_ID = {model.id: model for model in MODELS}
DEFAULT_MODEL = MODELS[0].id

# Asked in English, as the model was trained; naming the language, when Subtitld
# knows it, settles a doubtful accent.
PROMPT = 'Read all the {language}text in the image. Keep the line breaks.'

# How often a picture is looked at a second time, enlarged: whenever the model
# was less sure than this of any one token of its answer, or gave fewer lines
# than the picture has. Measured on 130 pictures (README.md): below 0.7 are
# nearly all the misread letters, and about four pictures in ten.
SECOND_LOOK_BELOW = {'fast': 0.0, 'balanced': 0.7, 'careful': 1.01}
DEFAULT_EFFORT = 'balanced'

# A subtitle is a few dozen tokens in any script; a picture of one, about a
# hundred. The makers run the model with at least 64 tokens a picture.
MAX_TOKENS = 256
CONTEXT = 8192
IMAGE_MIN_TOKENS = 64
IMAGE_MAX_TOKENS = 4096

# The languages the add-on was tried in, by their English names. The model
# reads others too, in the scripts of Qwen3.5's vocabulary; Thai was tried and
# left out, a quarter of its letters misread.
LANGUAGE_NAMES = {
    'ar': 'Arabic', 'cs': 'Czech', 'de': 'German', 'el': 'Greek', 'en': 'English', 'es': 'Spanish', 'fr': 'French',
    'he': 'Hebrew', 'hi': 'Hindi', 'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'pl': 'Polish',
    'pt': 'Portuguese', 'ru': 'Russian', 'tr': 'Turkish', 'uk': 'Ukrainian', 'vi': 'Vietnamese',
    'zh': 'Chinese',
}
LANGUAGES = tuple(LANGUAGE_NAMES)

# Other names the same languages come under: a disc's ISO 639-2 codes, Subtitld's own, old ones.
_ALIASES = {
    'ara': 'ar', 'cze': 'cs', 'ces': 'cs', 'ger': 'de', 'deu': 'de', 'gre': 'el', 'ell': 'el', 'eng': 'en',
    'spa': 'es', 'fre': 'fr', 'fra': 'fr', 'heb': 'he', 'iw': 'he', 'hin': 'hi', 'ita': 'it', 'jpn': 'ja',
    'kor': 'ko', 'pol': 'pl', 'por': 'pt', 'rus': 'ru', 'tur': 'tr', 'ukr': 'uk', 'vie': 'vi',
    'chi': 'zh', 'zho': 'zh', 'cmn': 'zh', 'yue': 'zh',
}


def language(tag) -> str:
    """The code in LANGUAGES a tag stands for ('pt-br', 'fre', 'cmn-hans-cn'), or ''."""
    code = str(tag or '').strip().lower().replace('_', '-').split('-', 1)[0]
    code = _ALIASES.get(code, code)
    return code if code in LANGUAGE_NAMES else ''


def prompt(tag) -> str:
    """The question, for subtitles in the language `tag`; one not in LANGUAGES is left out."""
    name = LANGUAGE_NAMES.get(language(tag), '')
    return PROMPT.format(language=f'{name} ' if name else '')
