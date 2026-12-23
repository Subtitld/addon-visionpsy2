"""manifest.json agrees with the code: task, languages, settings, version, model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from visionpsy2_addon import __main__ as addon
from visionpsy2_addon import __version__, spec

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))
FIELDS = {field['key']: field for field in MANIFEST['config_schema']['fields']}


def test_identity_and_version():
    assert MANIFEST['id'] == 'visionpsy2'
    assert MANIFEST['executable'] == 'bin/visionpsy2-addon'
    assert MANIFEST['tasks'] == ['ocr.recognize']
    assert MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == addon.ADDON_VERSION


def test_languages_match_the_code_and_were_tried():
    assert MANIFEST['languages'] == list(spec.LANGUAGES) == sorted(spec.LANGUAGES)


def test_every_setting_the_code_reads_is_declared():
    assert set(addon._options()) == set(FIELDS)


def test_setting_defaults_are_valid_and_held_to_range(monkeypatch):
    effort = FIELDS['effort']
    assert effort['default'] == spec.DEFAULT_EFFORT
    assert [option['value'] for option in effort['options']] == list(spec.SECOND_LOOK_BELOW)
    monkeypatch.setenv('VISIONPSY2_EFFORT', 'nonsense')
    assert addon._options()['effort'] == spec.DEFAULT_EFFORT
    for key, field in FIELDS.items():
        if field['type'] != 'int':
            continue
        assert field['min'] <= field['default'] <= field['max'], key
        monkeypatch.setenv(f'VISIONPSY2_{key.upper()}', str(field['max'] * 10 + 1))
        assert addon._options()[key] == field['max'], key
        monkeypatch.setenv(f'VISIONPSY2_{key.upper()}', str(field['min'] - 1))
        assert addon._options()[key] == field['min'], key


def test_the_models_are_the_pinned_ones():
    declared = {model['id']: model for model in MANIFEST['models']}
    assert set(declared) == set(spec.BY_ID)
    for model in spec.MODELS:
        entry = declared[model.id]
        assert (entry['repo'], entry['revision']) == (model.repo, model.revision)
        assert entry['size_mb'] == round(model.size / 1e6) and entry['bundled'] is False
        assert entry.get('default', False) is (model.id == spec.DEFAULT_MODEL)
        assert all(re.fullmatch(r'[0-9a-f]{64}', file.sha256) for file in model.files)
