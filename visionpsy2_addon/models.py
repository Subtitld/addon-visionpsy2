"""The model's weights: fetched on first use, checked, kept in the host's model cache.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

spec.MODELS says where each comes from: the makers' GGUF repositories on
Hugging Face, at a pinned revision. A model is two files, the language model
and its vision projector. They are fetched the first time a picture is read
with it, checked against their sha256, into the host's model cache
($SUBTITLD_MODELS_DIR/visionpsy2/<model>). An interrupted download resumes.
$HF_ENDPOINT points it at a mirror; $VISIONPSY2_MODEL_DIR at a folder that
already holds the two files, which are then used as they are.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import ADDON_ID, __version__, spec

log = logging.getLogger('visionpsy2_addon.models')

_CHUNK = 1 << 20
_VERIFIED = '.verified'


class Cancelled(Exception):
    """The request was cancelled."""


class DownloadError(Exception):
    """The weights could not be fetched or did not check out."""


def cache_root() -> Path:
    """$SUBTITLD_MODELS_DIR/<add-on id>."""
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def folder(model: spec.Model) -> Path:
    """Where the model's two files are, or will be."""
    own = (os.environ.get('VISIONPSY2_MODEL_DIR') or '').strip()
    return Path(os.path.expanduser(own)) if own else cache_root() / model.id


def paths(model: spec.Model) -> tuple[Path, Path]:
    """(language model, vision projector): the files llama-server loads."""
    return folder(model) / model.weights.name, folder(model) / model.projector.name


def present(model: spec.Model) -> bool:
    """True when both files are there at their size, checked once by sha256."""
    if not all(path.is_file() and path.stat().st_size == file.size for path, file in zip(paths(model), model.files)):
        return False
    if (os.environ.get('VISIONPSY2_MODEL_DIR') or '').strip():
        return True
    try:
        return (folder(model) / _VERIFIED).read_text(encoding='utf-8').strip() == model.revision
    except OSError:
        return False


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def ensure(model: spec.Model, progress: Callable[[int, int], None],
           cancel: Callable[[], bool]) -> tuple[Path, Path]:
    """The model's two files, downloaded first if missing. `progress(done, total)` is in bytes, over both."""
    found = paths(model)
    if present(model):
        return found
    if (os.environ.get('VISIONPSY2_MODEL_DIR') or '').strip():
        raise DownloadError(f'{folder(model)} ($VISIONPSY2_MODEL_DIR) does not hold {found[0].name} and {found[1].name}')
    folder(model).mkdir(parents=True, exist_ok=True)
    endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
    before = 0
    for path, file in zip(found, model.files):
        if not (path.is_file() and path.stat().st_size == file.size):
            url = f'{endpoint}/{model.repo}/resolve/{model.revision}/{file.name}'
            log.info('fetching %s (%s bytes)', url, f'{file.size:,}')
            _fetch(url, path, file.size, lambda done, _total, base=before: progress(base + done, model.size), cancel)
        if _sha256(path, cancel) != file.sha256:
            path.unlink()
            raise DownloadError(f'{file.name} does not match its pinned sha256; the download was discarded.')
        before += file.size
    (folder(model) / _VERIFIED).write_text(model.revision + '\n', encoding='utf-8')
    return found


def _fetch(url: str, dest: Path, size: int, progress: Callable[[int, int], None],
           cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        request = urllib.request.Request(url, headers=headers)
        try:
            # tls.configure_ca_bundle() has set SSL_CERT_FILE for the frozen
            # Linux and macOS builds; elsewhere this is the system's own store.
            with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context()) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                progress(have, size)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        have += len(chunk)
                        progress(have, size)
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != size:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {size:,}. Try again to resume.')
    os.replace(part, dest)
