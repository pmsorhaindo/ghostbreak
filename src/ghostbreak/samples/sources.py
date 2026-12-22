"""User sample roots and a read-only one-shot scanner (#147).

The user's sample folders are configured in ``<app_data>/sample-sources.json``.
:func:`discover_sources` suggests common macOS library locations that exist on
this machine; nothing is scanned until a root has been configured.

:func:`scan_sources` walks the enabled roots, keeps WAV/AIFF drum one-shots and
measures them into ``<app_data>/sample-features.json``, in the row layout of
:mod:`ghostbreak.samples.features` plus the root each file came from. Source
files are only ever opened for reading. Loops and stems are dropped by name,
then by file size and duration, then by the acoustic one-shot gate.

Both files hold private paths. They stay in app-data and are never committed.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any

from ghostbreak.appdata import (
    UnsafePath,
    open_folder,
    read_json,
    resolve_app_data,
    write_json,
)
from ghostbreak.samples.audio import decode_audio, probe_bytes
from ghostbreak.samples.features import (
    CACHE_VERSION,
    DEFAULT_CYMBAL_MAX_DURATION_S,
    OneShotGate,
    _build_feature_row,
    _to_analysis_rate,
    compute_calibration,
)
from ghostbreak.samples.index import _EXTENSIONS, _cue

SOURCES_SCHEMA = "ghostbreak.sample-sources"
FEATURES_SCHEMA = "ghostbreak.source-features"
SCHEMA_VERSION = 1
SOURCES_FILE = "sample-sources.json"
FEATURES_FILE = "sample-features.json"
CALIBRATION_FILE = "feature-calibration.json"

# Files measured per scan call. Measuring takes about 10 ms a file, and the
# RPC sidecar answers nothing else meanwhile; call again for the rest.
DEFAULT_SCAN_LIMIT = 500
MAX_SCAN_LIMIT = 5000

# Well above three seconds of 192 kHz stereo float. Skips stems unread.
MAX_ONE_SHOT_BYTES = 16 * 1024 * 1024

# (label, path below the home folder)
_HOME_CANDIDATES = (
    ("Splice", "Splice/sounds"),
    ("Loopcloud", "Library/Application Support/Loopcloud/assets"),
    ("Loopmasters", "Music/Loopmasters"),
    ("Native Instruments", "Documents/Native Instruments"),
)
_SHARED_FOLDER = Path("/Users") / "Shared"
_SHARED_PATTERN = "* Library"

# "break" is not here: a snare cut from a break is a one-shot, and the duration
# and onset gates catch whole breaks.
_LOOP_WORDS = frozenset(
    {
        "loop", "loops", "looping", "stem", "stems", "songstarter", "songstarters",
        "fill", "fills", "topper", "toppers", "bpm",
    }
)
_ONE_SHOT_WORDS = frozenset({"oneshot", "oneshots", "hit", "hits"})


@dataclass(frozen=True)
class SampleSource:
    """One configured sample root."""

    path: Path
    label: str
    enabled: bool = True

    @property
    def id(self) -> str:
        """Short stable id, so stored kits need not repeat the private path."""

        return hashlib.sha256(self.path.as_posix().encode("utf-8")).hexdigest()[:12]

    @property
    def available(self) -> bool:
        return _is_dir(self.path)

    def to_dict(self) -> dict[str, Any]:
        """Config JSON. :meth:`describe` adds the computed fields."""

        return {"path": str(self.path), "label": self.label, "enabled": self.enabled}

    def describe(self) -> dict[str, Any]:
        return {**self.to_dict(), "id": self.id, "available": self.available}


@dataclass(frozen=True)
class ScanResult:
    """Counts from one scan. ``remaining`` files still need measuring."""

    roots: tuple[dict[str, Any], ...]
    one_shots: Mapping[str, int]
    rejected: Mapping[str, int]
    measured: int
    reused: int
    remaining: int
    rows: tuple[dict[str, Any], ...] = field(repr=False, default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "roots": [dict(root) for root in self.roots],
            "one_shots": dict(self.one_shots),
            "one_shot_total": sum(self.one_shots.values()),
            "rejected": dict(self.rejected),
            "measured": self.measured,
            "reused": self.reused,
            "remaining": self.remaining,
            "complete": self.remaining == 0,
        }


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def discover_sources(
    home: Path | None = None, shared: Path = _SHARED_FOLDER
) -> list[SampleSource]:
    """Common sample-library folders that exist here. Looks, never writes."""

    base = Path.home() if home is None else Path(home)
    found = [
        SampleSource(base / relative, label)
        for label, relative in _HOME_CANDIDATES
        if _is_dir(base / relative)
    ]
    try:
        libraries = sorted(shared.glob(_SHARED_PATTERN))
    except OSError:
        libraries = []
    found.extend(SampleSource(path, path.name) for path in libraries if _is_dir(path))
    return found


def load_sources(app_data: str | Path | None = None) -> list[SampleSource]:
    """Configured roots in order; empty when nothing is configured."""

    raw = read_json(resolve_app_data(app_data) / SOURCES_FILE)
    if raw is None:
        return []
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != SOURCES_SCHEMA
        or raw.get("version") != SCHEMA_VERSION
        or not isinstance(raw.get("roots"), list)
    ):
        raise ValueError(f"{SOURCES_FILE} is not a version {SCHEMA_VERSION} source config")
    return [parse_source(item) for item in raw["roots"]]


def save_sources(
    sources: Sequence[SampleSource], app_data: str | Path | None = None
) -> list[SampleSource]:
    """Replace the configured roots. Folders may be offline, but not nested in app-data."""

    base = resolve_app_data(app_data)
    kept: dict[Path, SampleSource] = {}
    for source in sources:
        _safe_root(source.path, base)
        if source.path in kept:
            raise ValueError(f"sample root listed twice: {source.label!r}")
        kept[source.path] = source
    result = list(kept.values())
    write_json(
        base / SOURCES_FILE,
        {
            "schema": SOURCES_SCHEMA,
            "version": SCHEMA_VERSION,
            "roots": [source.to_dict() for source in result],
        },
    )
    return result


def _safe_root(path: Path, base: Path) -> Path:
    """The real folder behind a root, refusing the filesystem root and app-data.

    A root may itself be a symlink, for example to another disk, so the check
    is on where it leads. It is repeated whenever a root is used: an offline
    root can come back as something else.
    """

    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):  # RuntimeError: a symlink loop before Python 3.13
        raise ValueError("a sample root cannot be resolved") from None
    anchor = Path(resolved.anchor)
    if resolved == anchor or _same_folder(resolved, anchor):
        raise ValueError("a sample root cannot be the whole filesystem")
    # The second test sees through other spellings on case-insensitive disks.
    if resolved.is_relative_to(base) or any(
        _same_folder(folder, base) for folder in (resolved, *resolved.parents)
    ):
        raise ValueError("a sample root cannot be inside the app-data folder")
    return resolved


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def read_source(root: Path, relative: str, base: Path) -> bytes:
    """Read one scanned file, only if it is still a regular file inside ``root``.

    Folders below the root are opened one by one without following symlinks, so
    a file or folder replaced by a link after the scan is refused unread.
    """

    parts = PurePosixPath(relative).parts
    if not parts:
        raise UnsafePath("a source file needs a path")
    with open_folder(_safe_root(root, base), *parts[:-1]) as folder:
        return folder.read(parts[-1], MAX_ONE_SHOT_BYTES)


def parse_source(raw: object) -> SampleSource:
    """Read one root: an absolute path string, or ``{path, label?, enabled?}``."""

    if isinstance(raw, str):
        raw = {"path": raw}
    if not isinstance(raw, Mapping):
        raise ValueError("a sample root must be a path or an object with a path")
    if unknown := set(raw) - {"path", "label", "enabled"}:
        raise ValueError(f"unknown sample root keys {sorted(unknown)}")
    text = raw.get("path")
    if not isinstance(text, str) or not text or "\0" in text:
        raise ValueError("a sample root needs a non-empty path")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError("a sample root path must be absolute")
    path = Path(os.path.normpath(path))
    label = raw.get("label", path.name or str(path))
    enabled = raw.get("enabled", True)
    if not isinstance(label, str) or not label:
        raise ValueError("a sample root label must be a non-empty string")
    if not isinstance(enabled, bool):
        raise ValueError("a sample root's enabled must be a boolean")
    return SampleSource(path, label, enabled)


# ---------------------------------------------------------------------------
# Name taxonomy
# ---------------------------------------------------------------------------


def _words(name: str) -> str:
    """Split camel case, and ``openhat``-style words the index cues do not know."""

    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return re.sub(r"(?i)\b(open|closed)hat", r"\1 hat", spaced.replace("_", " "))


def _length_cue(name: str) -> str | None:
    """``"loop"``, ``"one_shot"``, or ``None`` when a name says neither or both."""

    text = _words(name).casefold()
    tokens = set(re.findall(r"[^\W\d_]+", text))
    loop = bool(tokens & _LOOP_WORDS)
    single = bool(tokens & _ONE_SHOT_WORDS) or bool(re.search(r"\bone[\s-]*shots?\b", text))
    if loop == single:
        return None
    return "loop" if loop else "one_shot"


def is_loop_path(relative: str) -> bool:
    """True when the filename, else its nearest telling folder, says loop or stem.

    ``Loops & One Shots/One Shots/kick.wav`` is a one-shot: a folder naming
    both says nothing, and the inner folder decides.
    """

    path = PurePosixPath(relative)
    for name in (path.stem, *reversed(path.parts[:-1])):
        if (cue := _length_cue(name)) is not None:
            return cue == "loop"
    return False


def classify_path(relative: str, root_name: str = "") -> str:
    """Drum class from the filename, else the nearest folder, else ``"other"``.

    The filename comes first, unlike :mod:`ghostbreak.samples.index`: library
    folders are often pack titles, not the contents of a sorted pool.
    """

    path = PurePosixPath(relative)
    for name in (path.stem, *reversed(path.parts[:-1]), root_name):
        if label := _cue(_words(name)):
            return label
    return "other"


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------


def scan_sources(
    app_data: str | Path | None = None, *, limit: int = DEFAULT_SCAN_LIMIT
) -> ScanResult:
    """Index one-shots under every enabled root, strictly read-only.

    Unchanged files (same root, path, size and mtime) are reused. At most
    ``limit`` new files are measured, spread over roots and drum classes so a
    partial scan is already usable; ``remaining`` says how many are left. Rows
    of an offline root are kept until it returns or is removed.
    """

    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_SCAN_LIMIT:
        raise ValueError(f"limit must be 1 to {MAX_SCAN_LIMIT}")
    base = resolve_app_data(app_data)
    sources = [source for source in load_sources(base) if source.enabled]
    if not sources:
        raise ValueError("no enabled sample sources; configure at least one root first")

    previous = {(row["root_id"], row["path"]): row for row in _read_rows(base)}
    rows: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    pending: dict[tuple[str, str], list[_Candidate]] = {}
    seen: set[Path] = set()
    roots: list[dict[str, Any]] = []
    reused = 0
    # Check every root before walking any of them.
    folders = {
        source.id: _safe_root(source.path, base) for source in sources if source.available
    }

    for source in sources:
        folder = folders.get(source.id)
        if folder is None:
            kept = [row for key, row in previous.items() if key[0] == source.id]
            rows.extend(kept)
            roots.append({**source.describe(), "audio_files": 0})
            continue
        count = 0
        for path, stat in _audio_files(folder, skip=base):
            if path in seen:  # nested roots: the first one configured wins
                continue
            seen.add(path)
            count += 1
            relative = path.relative_to(folder).as_posix()
            if is_loop_path(relative):
                rejected["loop_name"] += 1
                continue
            sample_class = classify_path(relative, source.path.name)
            if sample_class == "other":
                rejected["unclassified"] += 1
                continue
            if stat.st_size > MAX_ONE_SHOT_BYTES:
                rejected["duration"] += 1
                continue
            old = previous.get((source.id, relative))
            if (
                old is not None
                and old.get("cache_version") == CACHE_VERSION
                and old["size"] == stat.st_size
                and old["mtime_ns"] == stat.st_mtime_ns
            ):
                rows.append({**old, "class": sample_class})
                reused += 1
                continue
            pending.setdefault((source.id, sample_class), []).append(
                _Candidate(source, relative, sample_class, stat.st_size, stat.st_mtime_ns)
            )
        roots.append({**source.describe(), "audio_files": count})

    queue = _interleave(pending)
    rows.extend(_measure(candidate, base) for candidate in queue[:limit])

    for row in rows:
        if not row["one_shot"]:
            rejected[str(row["one_shot_reason"])] += 1
    rows.sort(key=lambda row: (row["root_id"], row["path"]))
    write_json(
        base / FEATURES_FILE,
        {"schema": FEATURES_SCHEMA, "version": SCHEMA_VERSION, "rows": rows},
        indent=None,
    )
    one_shots = unique_one_shots(rows)
    write_json(base / CALIBRATION_FILE, compute_calibration(one_shots))
    return ScanResult(
        roots=tuple(roots),
        one_shots=dict(sorted(Counter(row["class"] for row in one_shots).items())),
        rejected=dict(sorted(rejected.items())),
        measured=min(limit, len(queue)),
        reused=reused,
        remaining=max(0, len(queue) - limit),
        rows=tuple(rows),
    )


def load_library(app_data: str | Path | None = None) -> list[dict[str, Any]]:
    """Scanned one-shots whose root is configured, enabled and online now.

    One row per distinct file content. Each row gains ``source_root``, the
    folder to pass to :func:`read_source` with the row's ``path``.
    """

    base = resolve_app_data(app_data)
    online = {
        source.id: source
        for source in load_sources(base)
        if source.enabled and source.available
    }
    for source in online.values():
        _safe_root(source.path, base)
    return [
        {
            **row,
            "source_root": str(online[row["root_id"]].path),
            "root_label": online[row["root_id"]].label,
        }
        for row in unique_one_shots(
            row for row in _read_rows(base) if row["root_id"] in online
        )
    ]


def load_calibration(app_data: str | Path | None = None) -> dict[str, Any] | None:
    """Library percentiles written by the last scan, or ``None``."""

    raw = read_json(resolve_app_data(app_data) / CALIBRATION_FILE)
    if raw is not None and (not isinstance(raw, dict) or not isinstance(raw.get("roles"), dict)):
        raise ValueError(f"{CALIBRATION_FILE} is not a calibration document")
    return raw


def unique_one_shots(rows: Any) -> list[dict[str, Any]]:
    """Accepted rows, one per sha256 (first by root and path), sorted by sha256."""

    best: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda row: (row["root_id"], row["path"])):
        if row["one_shot"]:
            best.setdefault(row["sha256"], row)
    return [best[digest] for digest in sorted(best)]


@dataclass(frozen=True)
class _Candidate:
    source: SampleSource
    relative: str
    sample_class: str
    size: int
    mtime_ns: int


def _measure(candidate: _Candidate, base: Path) -> dict[str, Any]:
    """Measure one file. Unreadable or long files become rejected rows."""

    row: dict[str, Any] = {
        "sha256": None,
        "class": candidate.sample_class,
        "one_shot": False,
        "one_shot_reason": "unreadable",
        "cache_version": CACHE_VERSION,
    }
    try:
        payload = read_source(candidate.source.path, candidate.relative, base)
        info = probe_bytes(payload)
        if info.frames > DEFAULT_CYMBAL_MAX_DURATION_S * info.sample_rate:
            row["one_shot_reason"] = "duration"
        else:
            samples, rate = _to_analysis_rate(decode_audio(payload))
            row = _build_feature_row(
                digest=hashlib.sha256(payload).hexdigest(),
                relative=_without_loop_folders(candidate.relative),
                sample_class=candidate.sample_class,
                samples=samples,
                sample_rate=rate,
                pool_name="",
                overrides={},
                gate=OneShotGate(),
            )
    except Exception:  # noqa: BLE001 - one odd file must not end a library scan
        pass  # keeps the "unreadable" row, so the file is not retried until it changes
    row.update(
        root_id=candidate.source.id,
        path=candidate.relative,
        size=candidate.size,
        mtime_ns=candidate.mtime_ns,
    )
    return row


def _without_loop_folders(relative: str) -> str:
    """Drop folders naming loops: :func:`is_loop_path` has already ruled on them.

    The acoustic gate rejects any path with a loop word in it, which is wrong
    for ``Loops & One Shots/One Shots/kick.wav``.
    """

    path = PurePosixPath(relative)
    kept = [
        part
        for part in path.parts[:-1]
        if not set(re.findall(r"[^\W\d_]+", part.casefold())) & _LOOP_WORDS
    ]
    return PurePosixPath(*kept, path.name).as_posix()


def _interleave(pending: Mapping[tuple[str, str], list[_Candidate]]) -> list[_Candidate]:
    """Round-robin over (root, class), in a stable shuffled order within each.

    The shuffle keeps a partial scan from holding only the first pack
    alphabetically.
    """

    groups = [
        sorted(
            pending[key],
            key=lambda item: hashlib.sha256(item.relative.encode("utf-8")).digest(),
        )
        for key in sorted(pending)
    ]
    return [item for tier in zip_longest(*groups) for item in tier if item is not None]


def _audio_files(root: Path, *, skip: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Regular WAV/AIFF files below ``root``. Symlinks and hidden names are ignored."""

    try:
        with os.scandir(root) as listing:
            entries = sorted(listing, key=lambda entry: entry.name)
    except OSError:
        return
    for entry in entries:
        if entry.name.startswith("."):
            continue
        path = Path(entry.path)
        try:
            if entry.is_dir(follow_symlinks=False):
                if entry.name != skip.name or path.resolve() != skip:
                    yield from _audio_files(path, skip=skip)
            elif path.suffix.casefold() in _EXTENSIONS and entry.is_file(follow_symlinks=False):
                yield path, entry.stat(follow_symlinks=False)
        except OSError:
            continue


def _read_rows(base: Path) -> list[dict[str, Any]]:
    raw = read_json(base / FEATURES_FILE)
    if raw is None:
        return []
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != FEATURES_SCHEMA
        or not isinstance(raw.get("rows"), list)
    ):
        raise ValueError(f"{FEATURES_FILE} is not a source descriptor cache")
    return raw["rows"]


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


__all__ = [
    "DEFAULT_SCAN_LIMIT",
    "MAX_SCAN_LIMIT",
    "SampleSource",
    "ScanResult",
    "classify_path",
    "discover_sources",
    "is_loop_path",
    "load_calibration",
    "load_library",
    "load_sources",
    "parse_source",
    "read_source",
    "save_sources",
    "scan_sources",
    "unique_one_shots",
]
