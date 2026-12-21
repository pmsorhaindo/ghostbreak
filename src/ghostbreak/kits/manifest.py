"""Frozen kit manifest with a stable ``kit_id`` (#78).

Kits are private JSON under ``data/private/kits/``. Sample paths stay
pool-relative; load/save never leave that kits directory.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ghostbreak.samples.recipe import Recipe, RecipeError

CORE_ROLES = ("kick", "snare", "hat", "perc")
VARIANT_ROLES = (
    "ghost_snare",
    "alt_snare",
    "open_hat",
    "alt_hat",
    "alt_kick",
    "second_perc",
)
ALL_ROLES = frozenset((*CORE_ROLES, *VARIANT_ROLES))

KITS_ROOT = Path("data/private/kits")

_ROLE_CLASS = {
    "kick": "kick",
    "snare": "snare",
    "hat": "hat",
    "perc": "perc",
    "ghost_snare": "snare",
    "alt_snare": "snare",
    "open_hat": "hat",
    "alt_hat": "hat",
    "alt_kick": "kick",
    "second_perc": "perc",
}


@dataclass(frozen=True)
class KitFlags:
    """Optional processing recorded for one kit entry (#81).

    All fields are optional. ``trim`` and ``fold`` mirror the importer's
    ``trim_tail`` / ``fold_mono`` choices. ``short_name`` is the display-safe
    stem when short names were allocated. ``recipe`` (F5-G) is the full
    sample-processing :class:`~ghostbreak.samples.recipe.Recipe` the entry was
    or will be imported with; it replaces ``trim`` and ``fold`` the way
    ``import_samples(recipe=)`` replaces the flags, so setting both is an error.
    An empty recipe is the default import and is stored as ``None``, which
    keeps the manifest, and so ``kit_id``, as it was without one.
    """

    trim: bool | None = None
    fold: bool | None = None
    short_name: str | None = None
    recipe: Recipe | None = None

    def __post_init__(self) -> None:
        if self.recipe is None:
            return
        if not isinstance(self.recipe, Recipe):
            raise ValueError("flags.recipe must be a Recipe")
        if self.trim or self.fold:
            raise ValueError("flags.recipe cannot be combined with flags.trim or flags.fold")
        if not self.recipe.ops:
            object.__setattr__(self, "recipe", None)

    def effective_recipe(self) -> Recipe:
        """The recipe these flags import with: ``recipe``, else the one ``trim``/``fold`` make."""

        if self.recipe is not None:
            return self.recipe
        return Recipe.from_flags(trim_tail=bool(self.trim), fold_mono=bool(self.fold))

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.trim is not None:
            payload["trim"] = self.trim
        if self.fold is not None:
            payload["fold"] = self.fold
        if self.short_name is not None:
            payload["short_name"] = self.short_name
        if self.recipe is not None:
            payload["recipe"] = self.recipe.to_dict()
        return payload

    @classmethod
    def from_json(cls, raw: object) -> KitFlags:
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("kit entry flags must be an object")
        unknown = set(raw) - {"trim", "fold", "short_name", "recipe"}
        if unknown:
            raise ValueError(f"unknown kit flag keys: {sorted(unknown)}")
        trim = raw.get("trim")
        fold = raw.get("fold")
        short_name = raw.get("short_name")
        if trim is not None and not isinstance(trim, bool):
            raise ValueError("flags.trim must be a boolean")
        if fold is not None and not isinstance(fold, bool):
            raise ValueError("flags.fold must be a boolean")
        if short_name is not None and not isinstance(short_name, str):
            raise ValueError("flags.short_name must be a string")
        recipe = None
        if raw.get("recipe") is not None:
            try:
                recipe = Recipe.from_dict(raw["recipe"])
            except RecipeError as exc:
                raise ValueError(f"flags.recipe is not a valid recipe: {exc}") from exc
        return cls(trim=trim, fold=fold, short_name=short_name, recipe=recipe)


@dataclass(frozen=True)
class KitEntry:
    """One sample assigned to a kit role."""

    sha256: str
    relative_path: str
    flags: KitFlags = KitFlags()

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or not self.sha256:
            raise ValueError("kit entry sha256 must be a non-empty string")
        _validate_relative_path(self.relative_path)

    def to_json(self) -> dict[str, Any]:
        return {
            "flags": self.flags.to_json(),
            "relative_path": self.relative_path,
            "sha256": self.sha256,
        }

    @classmethod
    def from_json(cls, raw: object) -> KitEntry:
        if not isinstance(raw, dict):
            raise ValueError("kit entry must be an object")
        required = {"sha256", "relative_path"}
        missing = required - set(raw)
        if missing:
            raise ValueError(f"kit entry missing {sorted(missing)}")
        return cls(
            sha256=str(raw["sha256"]),
            relative_path=str(raw["relative_path"]),
            flags=KitFlags.from_json(raw.get("flags", {})),
        )


@dataclass(frozen=True)
class Kit:
    """Hashable description of a cohesive one-shot kit."""

    style: str
    seed: int
    core: Mapping[str, KitEntry]
    variants: Mapping[str, KitEntry]
    config_hash: str
    index_hash: str
    cache_version: int
    calibration_version: int

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if not isinstance(self.style, str) or not self.style:
            raise ValueError("style must be a non-empty string")
        object.__setattr__(self, "core", _validate_role_map(self.core, group="core"))
        object.__setattr__(
            self, "variants", _validate_role_map(self.variants, group="variants")
        )
        for name in ("config_hash", "index_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("cache_version", "calibration_version"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    def to_json(self) -> dict[str, Any]:
        return {
            "calibration_version": self.calibration_version,
            "cache_version": self.cache_version,
            "config_hash": self.config_hash,
            "core": {role: self.core[role].to_json() for role in sorted(self.core)},
            "index_hash": self.index_hash,
            "seed": self.seed,
            "style": self.style,
            "variants": {
                role: self.variants[role].to_json() for role in sorted(self.variants)
            },
        }

    @classmethod
    def from_json(cls, raw: object) -> Kit:
        if not isinstance(raw, dict):
            raise ValueError("kit must be a JSON object")
        required = {
            "style",
            "seed",
            "core",
            "variants",
            "config_hash",
            "index_hash",
            "cache_version",
            "calibration_version",
        }
        missing = required - set(raw)
        if missing:
            raise ValueError(f"kit missing {sorted(missing)}")
        return cls(
            style=str(raw["style"]),
            seed=int(raw["seed"]),
            core=_entries_from_json(raw["core"]),
            variants=_entries_from_json(raw["variants"]),
            config_hash=str(raw["config_hash"]),
            index_hash=str(raw["index_hash"]),
            cache_version=int(raw["cache_version"]),
            calibration_version=int(raw["calibration_version"]),
        )

    def canonical_bytes(self) -> bytes:
        """UTF-8 canonical JSON: sorted keys, compact separators."""

        return json.dumps(
            self.to_json(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")


def kit_id(kit: Kit) -> str:
    """Return ``sha256`` of the kit's canonical JSON."""

    return hashlib.sha256(kit.canonical_bytes()).hexdigest()


def role_class(role: str) -> str:
    """Map a kit role to the #34 sample class used by ``plan_variants``."""

    if role not in _ROLE_CLASS:
        raise ValueError(f"unknown kit role: {role!r}")
    return _ROLE_CLASS[role]


def save_kit(kit: Kit, name: str, *, root: Path | None = None) -> Path:
    """Write ``name.json`` under ``data/private/kits/`` (or ``root``)."""

    path = _kit_file(name, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (path.is_symlink() or not path.is_file()):
        raise ValueError("refusing to write through a symlink or non-file kit path")
    path.write_bytes(kit.canonical_bytes() + b"\n")
    return path


def load_kit(name: str, *, root: Path | None = None) -> Kit:
    """Load ``name.json`` from ``data/private/kits/`` (or ``root``)."""

    path = _kit_file(name, root=root)
    if path.is_symlink():
        raise ValueError(f"refusing to read a symlink kit path: {name!r}")
    if not path.is_file():
        raise ValueError(f"kit file not found: {name!r}")
    return Kit.from_json(json.loads(path.read_text(encoding="utf-8")))


def _entries_from_json(raw: object) -> dict[str, KitEntry]:
    if not isinstance(raw, dict):
        raise ValueError("kit role map must be an object")
    return {str(role): KitEntry.from_json(entry) for role, entry in raw.items()}


def _validate_role_map(
    entries: Mapping[str, KitEntry], *, group: str
) -> dict[str, KitEntry]:
    if not isinstance(entries, Mapping):
        raise ValueError(f"kit {group} must be a mapping")
    validated: dict[str, KitEntry] = {}
    for role, entry in entries.items():
        if not isinstance(role, str) or role not in ALL_ROLES:
            raise ValueError(f"unknown kit role: {role!r}")
        if group == "core" and role not in CORE_ROLES:
            raise ValueError(f"role {role!r} is not a core role")
        if group == "variants" and role not in VARIANT_ROLES:
            raise ValueError(f"role {role!r} is not a variant role")
        if not isinstance(entry, KitEntry):
            raise ValueError(f"kit {group}[{role!r}] must be a KitEntry")
        validated[role] = entry
    if group == "core":
        missing = [role for role in ("kick", "snare", "hat") if role not in validated]
        if missing:
            raise ValueError(f"kit core missing required roles: {missing}")
    return validated


def _validate_relative_path(relative: str) -> None:
    if not isinstance(relative, str) or not relative:
        raise ValueError("relative_path must be a non-empty string")
    path = Path(relative)
    if path.is_absolute() or relative.startswith(("/", "\\")):
        raise ValueError("relative_path must not be absolute")
    if ".." in path.parts:
        raise ValueError("relative_path must not contain '..'")
    if not path.parts:
        raise ValueError("relative_path must not be empty")


def _kit_file(name: str, *, root: Path | None) -> Path:
    """Resolve ``name`` to a path that stays under the kits root."""

    if not isinstance(name, str) or not name:
        raise ValueError("kit name must be a non-empty string")
    if Path(name).is_absolute() or name.startswith(("/", "\\")):
        raise ValueError("kit name must not be an absolute path")
    raw = Path(name)
    if ".." in raw.parts:
        raise ValueError("kit name must not contain '..'")
    if raw.suffix.casefold() == ".json":
        relative = raw
    else:
        if len(raw.parts) != 1 or not raw.name:
            raise ValueError("kit name must be a single path segment")
        relative = Path(f"{raw.name}.json")
    if ".." in relative.parts or relative.is_absolute():
        raise ValueError("kit name escapes the kits directory")

    base = KITS_ROOT if root is None else root
    candidate = base / relative
    if candidate.exists() and candidate.is_symlink():
        raise ValueError("refusing to read a symlink kit path")
    # Resolve against cwd so escapes like kits_root/../outside are caught.
    root_resolved = base.resolve()
    target = candidate.resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("kit path escapes data/private/kits/") from exc
    # Return the non-resolved path under ``base`` so callers see the
    # conventional relative location when ``root`` is omitted.
    return candidate
