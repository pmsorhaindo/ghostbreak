"""Adapt a :class:`Kit` to #64 ``plan_variants`` / ``write_lock_bank`` inputs.

Does not change ``select_samples``, ``plan_variants`` or ``write_lock_bank``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.kits.manifest import CORE_ROLES, Kit, role_class


@dataclass(frozen=True)
class VariantInputs:
    """Defaults and per-role variant sources in the shape #64 expects.

    ``rows`` are index-shaped mappings (``class`` + ``path``) suitable for
    :func:`ghostbreak.generator.variants.plan_variants` and
    :func:`ghostbreak.project.lockbank.write_lock_bank`. ``defaults`` are the
    Part default pool-relative paths in track order. ``variant_sources`` maps
    optional variant roles to their paths.
    """

    defaults: tuple[Path, ...]
    rows: tuple[dict[str, object], ...]
    variant_sources: Mapping[str, Path]


def kit_to_variant_inputs(kit: Kit) -> VariantInputs:
    """Return Part defaults and index rows for the #64 planner and lock writer."""

    defaults = tuple(
        Path(kit.core[role].relative_path)
        for role in CORE_ROLES
        if role in kit.core
    )
    variant_sources = {
        role: Path(entry.relative_path) for role, entry in sorted(kit.variants.items())
    }

    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for role in CORE_ROLES:
        entry = kit.core.get(role)
        if entry is None:
            continue
        _append_row(rows, seen, role_class(role), entry.relative_path, entry.sha256)
    for role, entry in sorted(kit.variants.items()):
        _append_row(rows, seen, role_class(role), entry.relative_path, entry.sha256)

    return VariantInputs(
        defaults=defaults,
        rows=tuple(rows),
        variant_sources=variant_sources,
    )


def _append_row(
    rows: list[dict[str, object]],
    seen: set[tuple[str, str]],
    sample_class: str,
    relative_path: str,
    digest: str,
) -> None:
    key = (sample_class, relative_path)
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "class": sample_class,
            "path": relative_path,
            "sha256": digest,
        }
    )
