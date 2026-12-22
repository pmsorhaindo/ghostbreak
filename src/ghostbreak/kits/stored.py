"""Read a stored app-data kit: its role map and one-shot WAVs (#150).

Read-only view of the folder the kit store writes (#147)::

    <app_data>/kits/<kit-id>/kit.json
    <app_data>/kits/<kit-id>/samples/*.wav

``kit.json`` holds ``"samples": {role: {"path": "samples/kick.wav", ...}}`` with
paths relative to the kit folder, and a display ``name``. A folder without
``kit.json`` is read by file name instead: ``samples/kick.wav`` is the kick.
Nothing outside the kit folder is ever opened or listed: ``kits/``, the kit
folder, ``kit.json`` and a listed ``samples/`` must not be links.

Roles are those of :mod:`ghostbreak.kits.manifest`. Tracks follow
:data:`ghostbreak.audition.render.ROLE_BY_TRACK`: 0 to 3 are the core roles and
4 to 7 the alternates, which fall back to the core sample they mirror.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.appdata import resolve_app_data
from ghostbreak.audition.render import AUX_FALLBACK_ROLE, ROLE_BY_TRACK, SAMPLE_RATE
from ghostbreak.contained import LinkedPathError, contained
from ghostbreak.kits.manifest import ALL_ROLES
from ghostbreak.samples.audio import probe, read_audio
from ghostbreak.samples.resample import resample_to_44100

KITS_FOLDER = "kits"
KIT_FILE = "kit.json"
SAMPLES_FOLDER = "samples"
REQUIRED_ROLES = ("kick", "snare", "hat")
# Longest one-shot voices() decodes, so an audition has bounded memory.
MAX_SAMPLE_SECONDS = 60.0

_KIT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


class StoredKitError(ValueError):
    """A stored kit is unreadable. Messages never include a filesystem path."""


class StoredKitNotFound(StoredKitError):
    """No stored kit has this id."""


def check_kit_id(kit_id: object) -> str:
    """Return ``kit_id`` when it is a plain folder name, else raise."""

    if not isinstance(kit_id, str) or not _KIT_ID.fullmatch(kit_id):
        raise StoredKitError("kit_id must be letters, digits, '-' and '_'")
    return kit_id


@dataclass(frozen=True)
class StoredKit:
    """One stored kit. ``files`` maps each role to a WAV inside ``folder``."""

    kit_id: str
    name: str
    folder: Path
    files: Mapping[str, Path]

    def track_files(self) -> dict[int, Path]:
        """Map each track the kit can voice to its WAV."""

        found: dict[int, Path] = {}
        for track, role in ROLE_BY_TRACK.items():
            path = self.files.get(role) or self.files.get(AUX_FALLBACK_ROLE.get(track, ""))
            if path is not None:
                found[track] = path
        return found

    def voices(self) -> dict[int, np.ndarray]:
        """Decode ``{track: float audio}`` at 44.1 kHz, levels untouched.

        Every header is checked against :data:`MAX_SAMPLE_SECONDS` before any
        sample is decoded.
        """

        for path in set(self.track_files().values()):
            info = probe(path)
            if info.frames > MAX_SAMPLE_SECONDS * info.sample_rate:
                raise StoredKitError(
                    f"kit {self.kit_id}: {path.name} is longer than {MAX_SAMPLE_SECONDS:g} s"
                )
        decoded: dict[Path, np.ndarray] = {}
        voices: dict[int, np.ndarray] = {}
        for track, path in self.track_files().items():
            if path not in decoded:
                data = read_audio(path)
                samples = data.samples
                if data.info.sample_rate != SAMPLE_RATE:
                    samples = resample_to_44100(samples, data.info.sample_rate)
                decoded[path] = samples
            voices[track] = decoded[path]
        return voices


def load_stored_kit(folder: str | Path) -> StoredKit:
    """Read the stored kit in ``folder``. Its id is the folder's name."""

    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise StoredKitNotFound("stored kit not found")
    root = folder.resolve()
    kit_id = check_kit_id(root.name)
    try:
        manifest = contained(root, KIT_FILE)
        # A manifest names its files, and each is checked below. Without one the
        # folder is listed, so check it first.
        samples = None if manifest.exists() else contained(root, SAMPLES_FOLDER)
    except LinkedPathError as exc:
        raise StoredKitError(f"kit {kit_id}: {exc}") from None
    if samples is None:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise StoredKitError(f"kit {kit_id} has an unreadable kit.json") from None
        names = _role_names(data, kit_id)
    else:
        data = {}
        names = {
            path.stem: path.relative_to(root).as_posix()
            for path in samples.glob("*.wav")
            if path.stem in ALL_ROLES
        }
    files = {role: _inside(root, name, kit_id, role) for role, name in sorted(names.items())}
    missing = [role for role in REQUIRED_ROLES if role not in files]
    if missing:
        raise StoredKitError(f"kit {kit_id} has no {', '.join(missing)} sample")
    name = data.get("name")
    return StoredKit(kit_id, name if isinstance(name, str) and name else kit_id, root, files)


def find_stored_kit(app_data: str | Path, kit_id: object) -> StoredKit:
    """Load ``<app_data>/kits/<kit_id>``."""

    checked = check_kit_id(kit_id)
    folder = contained(resolve_app_data(app_data), KITS_FOLDER) / checked
    if folder.is_symlink() or not folder.is_dir():
        raise StoredKitNotFound(f"no stored kit {checked}")
    return load_stored_kit(folder)


def _role_names(data: Any, kit_id: str) -> dict[str, str]:
    if not isinstance(data, Mapping):
        raise StoredKitError(f"kit {kit_id}: kit.json must hold an object")
    raw = data.get("samples")
    if not isinstance(raw, Mapping):
        raise StoredKitError(f"kit {kit_id}: kit.json has no samples")
    names: dict[str, str] = {}
    for role, value in raw.items():
        if role not in ALL_ROLES:
            continue
        path = value.get("path") if isinstance(value, Mapping) else None
        if not isinstance(path, str) or not path:
            raise StoredKitError(f"kit {kit_id}: role {role} names no file")
        names[role] = path
    return names


def _inside(root: Path, name: str, kit_id: str, role: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise StoredKitError(f"kit {kit_id}: the {role} sample is outside the kit folder")
    if not path.is_file():
        raise StoredKitError(f"kit {kit_id}: the {role} sample is missing")
    return path
