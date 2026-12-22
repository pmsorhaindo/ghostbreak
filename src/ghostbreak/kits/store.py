"""Generated kits stored in app-data with their own sample copies (#147).

Each kit is one folder::

    <app_data>/kits/<kit-id>/kit.json
    <app_data>/kits/<kit-id>/samples/<role>.wav

``kit.json`` embeds the :class:`~ghostbreak.kits.manifest.Kit` manifest with
paths relative to the kit folder, so the folder can be used as a sample pool
and the kit works when its original library is offline. ``<kit-id>`` is that
manifest's ``kit_id``.

Samples are byte-for-byte copies: nothing is resampled, trimmed or padded
(``docs/padding-policy.md``). Conversion for the Octatrack happens once, later,
in the normal importer. Source files are only read, and deleting a kit removes
only its own folder.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import statistics
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from ghostbreak.appdata import read_json, resolve_app_data, write_json
from ghostbreak.generator.patterns import Break, generate_bank
from ghostbreak.kits.evaluate import (
    GenreFit,
    LearnedPreference,
    RatedKit,
    evaluate_kit,
    load_preference,
)
from ghostbreak.kits.manifest import CORE_ROLES, Kit, KitEntry, kit_id, role_class
from ghostbreak.kits.preferences import default_prior, preference_score
from ghostbreak.kits.solve import (
    BuiltKit,
    _index_hash,
    _rows_feature_vector,
    build_kits,
    passes_decay_gate,
    style_fit_score,
)
from ghostbreak.kits.subgenres import GenreTarget, resolve_target
from ghostbreak.samples.audio import probe
from ghostbreak.samples.features import CALIBRATION_FIELDS
from ghostbreak.samples.manifest import sha256_file
from ghostbreak.samples.sources import load_calibration, load_library

KIT_SCHEMA = "ghostbreak.stored-kit"
SCHEMA_VERSION = 1
KITS_FOLDER = "kits"
KIT_FILE = "kit.json"
SAMPLES_FOLDER = "samples"
MAX_KITS = 8
MAX_NAME = 120

_KIT_ID = re.compile(r"[0-9a-f]{64}")
_SAMPLE_PATH = re.compile(rf"{SAMPLES_FOLDER}/[a-z_]+\.[a-z]+")
_GATE_BREAKS = 4
# When every candidate for a role rings past the decay gate, widen it for that
# role rather than fail. Small libraries often have no short enough kick.
_GATE_RELAXATION = (1.0, 2.0, 4.0)
_SHORTLIST_MIN = 3
_SHORTLIST_MAX = 32
_SHORTLIST_SHARE = 0.5
_SHORTLIST_TEMPERATURE = 0.15
# Largest spread (standard deviation over the library, per role) the learned
# preference may have. Style fit spreads by about this much on its 0–1 scale,
# so ratings can tilt a kit but not override its genre or end all variety.
_MAX_TASTE_SPREAD = 0.2


class KitNotFound(ValueError):
    """No stored kit has this id."""


class StaleLibrary(ValueError):
    """A scanned source file is gone or has changed; scan again."""


@dataclass(frozen=True)
class StoredKit:
    """One kit folder and its parsed ``kit.json``."""

    folder: Path
    document: Mapping[str, Any]

    @property
    def id(self) -> str:
        return self.document["kit_id"]

    @property
    def name(self) -> str:
        return self.document["name"]

    @property
    def target(self) -> GenreTarget:
        return resolve_target(self.document["genre"], self.document["subgenre"])

    @property
    def revision(self) -> int:
        """Learning revision the kit was generated with; 0 is folklore only."""

        learned = self.document["learned"]
        return 0 if learned is None else learned["revision"]

    @property
    def fit_score(self) -> float:
        return self.document["evaluation"]["score"]

    @property
    def rows(self) -> dict[str, dict[str, Any]]:
        """Role → descriptor row, for the evaluator."""

        return {
            role: {"sha256": sample["sha256"], **sample["descriptors"]}
            for role, sample in self.document["samples"].items()
        }

    def manifest(self) -> Kit:
        """The hashable kit. Its paths are relative to :attr:`folder`."""

        return Kit.from_json(self.document["manifest"])

    def sample_paths(self) -> dict[str, Path]:
        """Role → the kit's own copy of the sample."""

        return {
            role: self.folder / sample["path"]
            for role, sample in self.document["samples"].items()
        }

    def damaged_roles(self) -> list[str]:
        """Roles whose copied sample is missing or no longer matches its hash."""

        damaged = []
        for role, path in self.sample_paths().items():
            try:
                intact = sha256_file(path) == self.document["samples"][role]["sha256"]
            except OSError:
                intact = False
            if not intact:
                damaged.append(role)
        return sorted(damaged)

    def rated(self) -> RatedKit:
        return RatedKit(self.id, self.rows, self.fit_score, self.revision)


@dataclass(frozen=True)
class GenerateResult:
    """Kits from :func:`generate_kits`, best first.

    ``existing`` ids were already stored: the same library, target, seed and
    learned weights make the same kit. ``relaxed_gates`` maps a role to the
    decay-gate factor it needed when the preset's own left nothing.
    """

    kits: tuple[StoredKit, ...]
    existing: frozenset[str]
    relaxed_gates: Mapping[str, float]
    requested: int


def generate_kits(
    app_data: str | Path | None,
    genre: str,
    subgenre: str | None = None,
    *,
    seed: int = 0,
    count: int = 1,
    name: str | None = None,
    tempo: float | None = None,
) -> GenerateResult:
    """Choose kits from the scanned library, copy their samples and store them.

    ``tempo`` replaces the target's usual tempo in the decay gate. Fewer than
    ``count`` kits come back when the library cannot make that many.
    """

    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_KITS:
        raise ValueError(f"count must be 1 to {MAX_KITS}")
    if name is not None:
        name = _check_name(name)
    if tempo is not None and not (math.isfinite(tempo) and tempo > 0):
        raise ValueError("tempo must be a positive number")
    target = resolve_target(genre, subgenre)
    base = resolve_app_data(app_data)
    library = load_library(base)
    calibration = load_calibration(base)
    if not library or calibration is None:
        raise ValueError("no one-shots available; configure sample sources and scan them first")

    learned = load_preference(base, target)
    # Explicit zeros: the unrelated data/private/kit-weights.json must not leak in.
    if learned is None:
        weights = default_prior()
    else:
        weights = _temper(learned.weights_for(calibration), library, calibration)
    breaks = [
        replace(item, bpm_hint=target.bpm if tempo is None else tempo)
        for item in generate_bank(seed, _GATE_BREAKS, [target.style])
    ]
    shortlist, gates = _shortlist(library, breaks, target, calibration, weights, seed)
    built = build_kits(
        breaks,
        shortlist,
        replace(target.preset, k=max(gates.values())),
        count,
        seed,
        calibration=calibration,
        preference_weights=weights,
    )
    relaxed = {role: k for role, k in gates.items() if k > target.preset.k}

    by_sha = {row["sha256"]: row for row in library}
    index_hash = _index_hash(library)
    stored: dict[str, StoredKit] = {}
    existing: set[str] = set()
    for number, candidate in enumerate(built.kits, start=1):
        rows = {
            role: by_sha[entry.sha256]
            for role, entry in {**candidate.kit.core, **candidate.kit.variants}.items()
        }
        kit = _localize(candidate.kit, rows, index_hash)
        identifier = kit_id(kit)
        if identifier in stored:
            continue
        if (base / KITS_FOLDER / identifier).exists():
            existing.add(identifier)
            stored[identifier] = get_kit(base, identifier)
            continue
        if name is None:
            title = f"{target.label} {identifier[:6]}"
        else:
            title = name if len(built.kits) == 1 else f"{name} {number}"
        stored[identifier] = _store(
            base, kit, rows, candidate, target, calibration, learned, title
        )
    return GenerateResult(tuple(stored.values()), frozenset(existing), relaxed, count)


def list_kits(app_data: str | Path | None = None) -> tuple[list[StoredKit], list[str]]:
    """Stored kits, newest first, and the ids of folders that cannot be read."""

    kits: list[StoredKit] = []
    unreadable: list[str] = []
    for identifier in _stored_ids(resolve_app_data(app_data)):
        try:
            kits.append(get_kit(app_data, identifier))
        except (OSError, ValueError):
            unreadable.append(identifier)
    kits.sort(key=lambda kit: kit.id)
    kits.sort(key=lambda kit: kit.document["created_at"], reverse=True)
    return kits, unreadable


def get_kit(app_data: str | Path | None, identifier: str) -> StoredKit:
    """Load one stored kit. Needs only the kit's own folder."""

    folder = _kit_folder(app_data, identifier)
    document = read_json(folder / KIT_FILE)
    _check_document(document, identifier)
    return StoredKit(folder, document)


def rename_kit(app_data: str | Path | None, identifier: str, name: str) -> StoredKit:
    """Change the display name. The id and folder stay the same."""

    kit = get_kit(app_data, identifier)
    document = {**kit.document, "name": _check_name(name)}
    write_json(kit.folder / KIT_FILE, document)
    return StoredKit(kit.folder, document)


def delete_kit(app_data: str | Path | None, identifier: str) -> None:
    """Remove one kit's folder and nothing else, even if its JSON is damaged."""

    folder = _kit_folder(app_data, identifier)
    # Out of the listing in one step, then removed. rmtree never follows links.
    doomed = Path(mkdtemp(prefix=".deleted-", dir=folder.parent))
    try:
        folder.rename(doomed / identifier)
    finally:
        shutil.rmtree(doomed)


def evaluate_stored(
    app_data: str | Path | None, kit: StoredKit, target: GenreTarget | None = None
) -> GenreFit:
    """Evaluate a stored kit, by default against the target it was made for."""

    return evaluate_kit(
        kit.rows,
        kit.target if target is None else target,
        calibration_for(app_data, kit),
    )


def calibration_for(app_data: str | Path | None, kit: StoredKit) -> Mapping[str, Any]:
    """The library's current percentiles, or the kit's own copy without a full library."""

    current = load_calibration(app_data)
    if current is not None and set(CORE_ROLES) <= set(current["roles"]):
        return current
    return kit.document["calibration"]


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------


def _shortlist(
    library: Sequence[Mapping[str, Any]],
    breaks: Sequence[Break],
    target: GenreTarget,
    calibration: Mapping[str, Any],
    weights: Mapping[str, float],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """A few good candidates per role, varied by ``seed``.

    The beam search only samples exact ties, so on its own every seed would
    give the same kit, and its cost grows with the whole library. Candidates
    are ranked by fit and preference plus Gumbel noise keyed on the seed and
    the sample: a sample's noise does not depend on its score, so ratings move
    kits in a predictable direction under a fixed seed.
    """

    chosen: list[dict[str, Any]] = []
    gates: dict[str, float] = {}
    for role in CORE_ROLES:
        pool = [row for row in library if row["class"] == role]
        passing: list[Mapping[str, Any]] = []
        for factor in _GATE_RELAXATION:
            gates[role] = target.preset.k * factor
            passing = [
                row for row in pool if passes_decay_gate(row, breaks, role, k=gates[role])
            ]
            if passing:
                break
        if not passing:
            reason = "all ring too long at this tempo" if pool else "none have been scanned"
            raise ValueError(
                f"no usable {role} one-shots for {target.label}: "
                f"{len(pool)} in the library, {reason}"
            )

        def rank(row: Mapping[str, Any]) -> tuple[float, str]:
            fit = target.preset.weights.get("style_fit", 1.0) * style_fit_score(
                row, role, target.preset, calibration
            )
            taste = _taste(row, role, weights, calibration)
            noise = _SHORTLIST_TEMPERATURE * _gumbel(seed, row["sha256"])
            return -(fit + taste + noise), row["sha256"]

        filled = [_fill_missing(row, role, calibration) for row in passing]
        share = math.ceil(_SHORTLIST_SHARE * len(filled))
        size = min(max(share, _SHORTLIST_MIN), _SHORTLIST_MAX)
        chosen.extend(sorted(filled, key=rank)[:size])
    return chosen, gates


def _temper(
    weights: Mapping[str, float],
    library: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
) -> dict[str, float]:
    """Scale all weights down together until no role exceeds the taste limit."""

    spread = 0.0
    for role in CORE_ROLES:
        tastes = [
            _taste(_fill_missing(row, role, calibration), role, weights, calibration)
            for row in library
            if row["class"] == role
        ]
        if tastes:
            spread = max(spread, statistics.pstdev(tastes))
    factor = min(1.0, _MAX_TASTE_SPREAD / spread) if spread else 1.0
    return {key: factor * value for key, value in weights.items()}


def _taste(
    row: Mapping[str, Any],
    role: str,
    weights: Mapping[str, float],
    calibration: Mapping[str, Any],
) -> float:
    return preference_score(
        _rows_feature_vector({role: row}), weights, calibration=calibration
    )


def _gumbel(seed: int, digest: str) -> float:
    raw = hashlib.sha256(f"{seed}:{digest}".encode("ascii")).digest()
    uniform = (int.from_bytes(raw[:8], "big") + 0.5) / 2**64
    return -math.log(-math.log(uniform))


def _fill_missing(
    row: Mapping[str, Any], role: str, calibration: Mapping[str, Any]
) -> dict[str, Any]:
    """Give unmeasured descriptors the library median.

    The preference term reads a missing value as zero, which would reward or
    punish, say, a hit whose tail never falls 40 dB.
    """

    anchors = calibration["roles"].get(role, {})
    filled = {**row, "timbre": dict(row["timbre"]), "envelope": dict(row["envelope"])}
    for name in CALIBRATION_FIELDS:
        block = filled["envelope" if name.startswith("decay_") else "timbre"]
        if block.get(name) is None and name in anchors:
            block[name] = anchors[name]["p50"]
    return filled


# ---------------------------------------------------------------------------
# Storing
# ---------------------------------------------------------------------------


def _localize(kit: Kit, rows: Mapping[str, Mapping[str, Any]], index_hash: str) -> Kit:
    """The kit as stored: paths inside its folder, hash of the whole library."""

    def entries(group: Mapping[str, KitEntry]) -> dict[str, KitEntry]:
        return {
            role: KitEntry(entry.sha256, _sample_path(role, rows[role]), entry.flags)
            for role, entry in group.items()
        }

    return replace(
        kit, core=entries(kit.core), variants=entries(kit.variants), index_hash=index_hash
    )


def _sample_path(role: str, row: Mapping[str, Any]) -> str:
    return f"{SAMPLES_FOLDER}/{role}{Path(row['path']).suffix.casefold()}"


def _store(
    base: Path,
    kit: Kit,
    rows: Mapping[str, Mapping[str, Any]],
    built: BuiltKit,
    target: GenreTarget,
    calibration: Mapping[str, Any],
    learned: LearnedPreference | None,
    name: str,
) -> StoredKit:
    """Assemble the folder under a temporary name, then move it into place."""

    identifier = kit_id(kit)
    root = base / KITS_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".new-", dir=root))
    try:
        (staging / SAMPLES_FOLDER).mkdir()
        samples = {}
        for role, row in sorted(rows.items()):
            relative = _sample_path(role, row)
            _copy_sample(row, staging / relative)
            info = probe(staging / relative)
            samples[role] = {
                "path": relative,
                "sha256": row["sha256"],
                "subrole": row["subrole"],
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "bit_depth": info.bits,
                "frames": info.frames,
                "source": {
                    "root_id": row["root_id"],
                    "root_label": row["root_label"],
                    "path": row["path"],
                },
                "descriptors": {
                    "class": role_class(role),
                    "subrole": row["subrole"],
                    "timbre": {k: v for k, v in row["timbre"].items() if k != "undefined"},
                    "envelope": dict(row["envelope"]),
                },
            }
        scores = built.scores
        document = {
            "schema": KIT_SCHEMA,
            "version": SCHEMA_VERSION,
            "kit_id": identifier,
            "name": name,
            "genre": target.genre,
            "subgenre": target.subgenre,
            "seed": kit.seed,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "pad_leading": False,
            "manifest": kit.to_json(),
            "samples": samples,
            "scores": {
                "total": scores.total,
                "style_fit": scores.style_fit,
                "cohesion": scores.cohesion,
                "pack_bonus": scores.pack_bonus,
                "masking": scores.masking,
                "preference": scores.details.get("preference", 0.0),
            },
            "learned": None if learned is None else learned.describe(),
            "calibration": {
                **calibration,
                "roles": {role: calibration["roles"][role] for role in CORE_ROLES},
            },
            "evaluation": evaluate_kit(rows, target, calibration).to_dict(),
        }
        write_json(staging / KIT_FILE, document)
        staging.chmod(0o755)  # mkdtemp makes it 0700
        folder = staging.rename(root / identifier)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return StoredKit(folder, document)


def _copy_sample(row: Mapping[str, Any], destination: Path) -> None:
    """Copy the bytes that were scanned, or fail; never store something else."""

    try:
        payload = Path(row["source_path"]).read_bytes()
    except OSError as exc:
        raise StaleLibrary("a chosen source sample cannot be read; scan again") from exc
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise StaleLibrary("a chosen source sample changed since the scan; scan again")
    destination.write_bytes(payload)


def _stored_ids(base: Path) -> Iterator[str]:
    root = base / KITS_FOLDER
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if _KIT_ID.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                yield path.name


def _kit_folder(app_data: str | Path | None, identifier: object) -> Path:
    """The existing folder for a kit id. An id is a hash, so it cannot leave the store."""

    if not isinstance(identifier, str) or not _KIT_ID.fullmatch(identifier):
        raise ValueError("a kit id is 64 lowercase hex digits")
    folder = resolve_app_data(app_data) / KITS_FOLDER / identifier
    if folder.is_symlink() or not folder.is_dir():
        raise KitNotFound("no stored kit has this id")
    return folder


def _check_document(document: Any, identifier: str) -> None:
    if (
        not isinstance(document, dict)
        or document.get("schema") != KIT_SCHEMA
        or document.get("version") != SCHEMA_VERSION
        or document.get("kit_id") != identifier
    ):
        raise ValueError(f"{KIT_FILE} is not a version {SCHEMA_VERSION} stored kit")
    required = {
        "name", "genre", "subgenre", "seed", "created_at", "manifest", "samples",
        "scores", "learned", "calibration", "evaluation",
    }  # fmt: skip
    if missing := required - set(document):
        raise ValueError(f"{KIT_FILE} is missing {sorted(missing)}")
    manifest = Kit.from_json(document["manifest"])
    if kit_id(manifest) != identifier:
        raise ValueError(f"{KIT_FILE} manifest does not match its kit id")
    resolve_target(document["genre"], document["subgenre"])
    entries = {**manifest.core, **manifest.variants}
    samples = document["samples"]
    if not isinstance(samples, dict) or set(samples) != set(entries):
        raise ValueError(f"{KIT_FILE} samples do not match its manifest")
    for role, entry in entries.items():
        if (
            samples[role].get("path") != entry.relative_path
            or samples[role].get("sha256") != entry.sha256
            or not _SAMPLE_PATH.fullmatch(entry.relative_path)
        ):
            raise ValueError(f"{KIT_FILE} has a bad {role} sample entry")


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a kit name must be a non-empty string")
    text = name.strip()
    if len(text) > MAX_NAME or not text.isprintable():
        raise ValueError(f"a kit name is at most {MAX_NAME} printable characters")
    return text


__all__ = [
    "MAX_KITS",
    "GenerateResult",
    "KitNotFound",
    "StaleLibrary",
    "StoredKit",
    "calibration_for",
    "delete_kit",
    "evaluate_stored",
    "generate_kits",
    "get_kit",
    "list_kits",
    "rename_kit",
]
