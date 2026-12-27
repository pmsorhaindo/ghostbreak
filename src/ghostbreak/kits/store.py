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
only its own folder. The store is owner-only and its folders are opened without
following symlinks (:class:`ghostbreak.appdata.Folder`).
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ghostbreak.appdata import (
    Folder,
    UnsafePath,
    is_finite_number,
    open_folder,
    parse_json,
    resolve_app_data,
)
from ghostbreak.generator.patterns import Break, generate_bank
from ghostbreak.kits.evaluate import (
    GenreFit,
    LearnedPreference,
    RatedKit,
    evaluate_kit,
    is_revision,
    is_score,
    load_preference,
)
from ghostbreak.kits.manifest import CORE_ROLES, Kit, KitEntry, kit_id, role_class
from ghostbreak.kits.preferences import default_prior, preference_scorer
from ghostbreak.kits.solve import (
    BuiltKit,
    _index_hash,
    _rows_feature_vector,
    build_kits,
    passes_decay_gate,
    style_fit_score,
)
from ghostbreak.kits.subgenres import GenreTarget, resolve_target
from ghostbreak.samples.audio import AudioInfo, probe_bytes
from ghostbreak.samples.features import CALIBRATION_FIELDS
from ghostbreak.samples.sources import (
    MAX_ONE_SHOT_BYTES,
    load_calibration,
    load_library,
    read_source,
)

KIT_SCHEMA = "ghostbreak.stored-kit"
SCHEMA_VERSION = 1
KITS_FOLDER = "kits"
KIT_FILE = "kit.json"
SAMPLES_FOLDER = "samples"
MAX_KITS = 8
MAX_NAME = 120
_MAX_DOCUMENT_BYTES = 4 * 1024 * 1024  # a real kit.json is about 30 kB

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
        """Roles without an intact copy in this folder.

        A missing or changed file is damaged. So is a symlink, even one to
        identical bytes: the kit must not depend on files outside itself.
        """

        samples = self.document["samples"]
        try:
            folder = open_folder(
                self.folder.parents[1], KITS_FOLDER, self.folder.name, SAMPLES_FOLDER
            )
        except OSError:
            return sorted(samples)
        damaged = []
        with folder:
            for role, sample in samples.items():
                try:
                    payload = folder.read(Path(sample["path"]).name, MAX_ONE_SHOT_BYTES)
                except OSError:
                    damaged.append(role)
                    continue
                if hashlib.sha256(payload).hexdigest() != sample["sha256"]:
                    damaged.append(role)
        return sorted(damaged)

    def rated(self) -> RatedKit:
        return RatedKit(self.id, self.rows, self.target, self.fit_score, self.revision)


@dataclass(frozen=True)
class GenerateResult:
    """Kits from :func:`generate_kits`, best first.

    ``existing`` ids were already stored: the same library, target, seed and
    learned weights make the same kit. ``repaired`` are the existing ones whose
    samples were damaged and have been copied again. ``relaxed_gates`` maps a role to the
    decay-gate factor it needed when the preset's own left nothing.
    """

    kits: tuple[StoredKit, ...]
    existing: frozenset[str]
    relaxed_gates: Mapping[str, float]
    requested: int
    repaired: frozenset[str] = frozenset()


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
    repaired: set[str] = set()
    with open_folder(base, KITS_FOLDER, create=True) as kits:
        for number, candidate in enumerate(built.kits, start=1):
            rows = {
                role: by_sha[entry.sha256]
                for role, entry in {**candidate.kit.core, **candidate.kit.variants}.items()
            }
            kit = _localize(candidate.kit, rows, index_hash)
            identifier = kit_id(kit)
            if identifier in stored:
                continue
            if kits.exists(identifier):
                if not kits.is_folder(identifier):
                    raise UnsafePath("a stored kit is a symlink or not a folder")
                found = get_kit(base, identifier)
                if found.damaged_roles():
                    _repair(kits, found, rows, base)
                    repaired.add(identifier)
                existing.add(identifier)
                stored[identifier] = found
                continue
            if name is None:
                title = f"{target.label} {identifier[:6]}"
            else:
                title = name if len(built.kits) == 1 else f"{name} {number}"
            stored[identifier] = _store(
                kits, base, kit, rows, candidate, target, calibration, learned, title
            )
    return GenerateResult(
        tuple(stored.values()), frozenset(existing), relaxed, count, frozenset(repaired)
    )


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

    with _open_store(app_data, identifier) as kits, kits.child(identifier) as folder:
        return StoredKit(folder.path, _read_document(folder, identifier))


def rename_kit(app_data: str | Path | None, identifier: str, name: str) -> StoredKit:
    """Change the display name. The id and folder stay the same."""

    name = _check_name(name)
    with _open_store(app_data, identifier) as kits, kits.child(identifier) as folder:
        document = {**_read_document(folder, identifier), "name": name}
        folder.write_json(KIT_FILE, document)
        return StoredKit(folder.path, document)


def delete_kit(app_data: str | Path | None, identifier: str) -> None:
    """Remove one kit's folder and nothing else, even if its JSON is damaged."""

    with _open_store(app_data, identifier) as kits:
        # Out of the listing in one step, then removed.
        doomed = kits.make_temporary(".deleted-")
        try:
            with kits.child(doomed) as target:
                kits.rename(identifier, target, identifier)
        finally:
            kits.remove_tree(doomed)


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
    preference = preference_scorer(weights, calibration=calibration)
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
            taste = _taste(row, role, preference)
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
    preference = preference_scorer(weights, calibration=calibration)
    for role in CORE_ROLES:
        tastes = [
            _taste(_fill_missing(row, role, calibration), role, preference)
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
    preference: Callable[[Sequence[float]], float],
) -> float:
    return preference(_rows_feature_vector({role: row}))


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
    kits: Folder,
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
    staging = kits.make_temporary(".new-")
    try:
        with kits.child(staging) as folder:
            samples = {}
            for role, info in _copy_samples(folder, rows, base).items():
                row = rows[role]
                samples[role] = {
                    "path": _sample_path(role, row),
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
            folder.write_json(KIT_FILE, document)
        kits.rename(staging, kits, identifier)
    except BaseException:
        with suppress(OSError):
            kits.remove_tree(staging)
        raise
    return StoredKit(kits.path / identifier, document)


def _repair(
    kits: Folder, kit: StoredKit, rows: Mapping[str, Mapping[str, Any]], base: Path
) -> None:
    """Replace a kit's samples folder with fresh copies. ``kit.json`` is kept.

    The old folder is moved aside, not written into: it may be a link. If the
    new one cannot take its place, the old one is moved back. If that fails
    too, it stays in the ``.new-*`` folder, because it may hold the only copies.
    """

    staging = kits.make_temporary(".new-")
    keep_staging = False
    try:
        with kits.child(staging) as fresh, kits.child(kit.id) as folder:
            _copy_samples(fresh, rows, base)
            try:
                if folder.exists(SAMPLES_FOLDER):
                    folder.rename(SAMPLES_FOLDER, fresh, "replaced")
                fresh.rename(SAMPLES_FOLDER, folder, SAMPLES_FOLDER)
            except BaseException:
                keep_staging = True
                with suppress(OSError):  # report the first failure, not this one
                    if fresh.exists("replaced") and not folder.exists(SAMPLES_FOLDER):
                        fresh.rename("replaced", folder, SAMPLES_FOLDER)
                    keep_staging = False
                raise
    finally:
        if not keep_staging:
            with suppress(OSError):
                kits.remove_tree(staging)


def _copy_samples(
    folder: Folder, rows: Mapping[str, Mapping[str, Any]], base: Path
) -> dict[str, AudioInfo]:
    """Copy the bytes that were scanned, or fail; never store something else."""

    copied = {}
    with folder.child(SAMPLES_FOLDER, create=True) as samples:
        for role, row in sorted(rows.items()):
            try:
                payload = read_source(Path(row["source_root"]), row["path"], base)
            except (OSError, ValueError):
                raise StaleLibrary(
                    "a chosen source sample cannot be read; scan again"
                ) from None
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise StaleLibrary("a chosen source sample changed since the scan; scan again")
            samples.write_new(Path(_sample_path(role, row)).name, payload)
            copied[role] = probe_bytes(payload)
    return copied


def _stored_ids(base: Path) -> list[str]:
    try:
        kits = open_folder(base, KITS_FOLDER)
    except FileNotFoundError:
        return []
    with kits:
        return [name for name in kits.names() if _KIT_ID.fullmatch(name) and kits.is_folder(name)]


def _open_store(app_data: str | Path | None, identifier: object) -> Folder:
    """The open kits folder, after checking that it holds a kit with this id."""

    if not isinstance(identifier, str) or not _KIT_ID.fullmatch(identifier):
        raise ValueError("a kit id is 64 lowercase hex digits")
    try:
        kits = open_folder(resolve_app_data(app_data), KITS_FOLDER)
    except FileNotFoundError:
        raise KitNotFound("no stored kit has this id") from None
    if not kits.is_folder(identifier):
        with kits:
            raise KitNotFound("no stored kit has this id")
    return kits


def _read_document(folder: Folder, identifier: str) -> dict[str, Any]:
    """Load and check ``kit.json``. Whatever is wrong with it is a ``ValueError``."""

    try:
        document = parse_json(folder.read(KIT_FILE, _MAX_DOCUMENT_BYTES))
        _check_document(document, identifier)
    except FileNotFoundError:
        raise ValueError(f"{KIT_FILE} is missing") from None
    except (AttributeError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError(f"{KIT_FILE} is malformed") from exc
    return document


def _check_document(document: Any, identifier: str) -> None:
    if (
        not isinstance(document, dict)
        or document.get("schema") != KIT_SCHEMA
        or document.get("version") != SCHEMA_VERSION
        or document.get("kit_id") != identifier
    ):
        raise ValueError(f"{KIT_FILE} is not a version {SCHEMA_VERSION} stored kit")
    required = {
        "name", "genre", "subgenre", "seed", "created_at", "pad_leading", "manifest",
        "samples", "scores", "learned", "calibration", "evaluation",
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
            not isinstance(samples[role], dict)
            or samples[role].get("path") != entry.relative_path
            or samples[role].get("sha256") != entry.sha256
            or not _SAMPLE_PATH.fullmatch(entry.relative_path)
            or not _valid_descriptors(samples[role].get("descriptors"))
        ):
            raise ValueError(f"{KIT_FILE} has a bad {role} sample entry")

    learned, scores = document["learned"], document["scores"]
    valid = {
        "name": isinstance(document["name"], str),
        "seed": type(document["seed"]) is int,
        "created_at": isinstance(document["created_at"], str),
        "pad_leading": isinstance(document["pad_leading"], bool),
        "learned": learned is None
        or (isinstance(learned, dict) and is_revision(learned.get("revision"))),
        "scores": isinstance(scores, dict) and all(map(is_finite_number, scores.values())),
        "calibration": _valid_calibration(document["calibration"]),
        "evaluation": _valid_evaluation(document["evaluation"]),
    }
    if bad := [name for name, good in valid.items() if not good]:
        raise ValueError(f"{KIT_FILE} has a bad {', '.join(bad)}")


def _valid_descriptors(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(block := value.get(name), dict)
        and all(is_finite_number(v) for v in block.values() if type(v) in (int, float))
        for name in ("timbre", "envelope")
    )


def _valid_calibration(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(roles := value.get("roles"), dict)
        and set(CORE_ROLES) <= set(roles)
        and all(
            isinstance(fields, dict)
            and all(
                isinstance(anchors, dict)
                and {"p25", "p50", "p75"} <= set(anchors)
                and all(map(is_finite_number, anchors.values()))
                for anchors in fields.values()
            )
            for fields in roles.values()
        )
    )


def _valid_evaluation(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and is_score(value.get("score"))
        and all(isinstance(value.get(name), dict) for name in ("components", "roles"))
        and all(isinstance(value.get(name), list) for name in ("strengths", "warnings"))
    )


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
