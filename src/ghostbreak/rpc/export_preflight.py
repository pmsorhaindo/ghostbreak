"""RPC handlers for ``export.project`` and ``preflight.run`` (#107 F4-H).

Both methods stay strictly inside the server's ``--test-card`` folder:
``export.project`` writes a new set inside it, and ``preflight.run`` inspects
an existing set inside it. Nothing ever reads or touches sibling folders
outside ``<card-folder>``.
"""

from __future__ import annotations

import math
import os
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ghostbreak.appdata import resolve_app_data
from ghostbreak.contained import LinkedPathError
from ghostbreak.kits.stored import StoredKitNotFound, find_stored_kit
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.bankwrite import MODWERK_OS_VERSION
from ghostbreak.project.card import CardWriteError, _segment
from ghostbreak.project.export import export_project
from ghostbreak.project.kitbanks import DEFAULT_FLEX_RAM_MB
from ghostbreak.project.lockregistry import (
    DEFAULT_ALLOWED_LOCKS,
    LOCK_ENTRIES_BY_INDEX,
    resolve_allowed_locks,
)
from ghostbreak.project.preflight import Expectations, check_set
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import KIT_NOT_FOUND, STORE_ERROR, RpcError, invalid_params

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context


def _require_test_card(ctx: Context, method: str) -> Path:
    root = ctx.test_card
    if root is None:
        raise invalid_params(f"{method} needs the server's --test-card setting")
    return root


def _app_data_root(ctx: Context) -> Path:
    return resolve_app_data(ctx.app_data).resolve()


def _norm_component(part: str) -> str:
    return unicodedata.normalize("NFC", part).casefold()


def _split_existing(path: Path) -> tuple[Path, tuple[str, ...]]:
    """Split ``path`` into ``(deepest_existing_ancestor, remaining_parts)``."""

    resolved = path.resolve()
    tail: list[str] = []
    cur = resolved
    while True:
        try:
            os.stat(cur)
            return cur, tuple(reversed(tail))
        except (FileNotFoundError, NotADirectoryError):
            parent = cur.parent
            if parent == cur:
                return cur, tuple(reversed(tail))
            tail.append(cur.name)
            cur = parent


def _same_fs_entry(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _is_within_or_same(path: Path, ancestor: Path) -> bool:
    """Return True when ``path`` is ``ancestor`` or lies beneath it.

    Uses filesystem identity (``os.path.samefile`` / inode) for existing
    directories and ancestors so case-insensitive or Unicode-normalized
    aliases cannot bypass containment checks, and compares any remaining
    prospective suffix components case- and normalization-insensitively.
    """

    p_anchor, p_tail = _split_existing(path)
    a_anchor, a_tail = _split_existing(ancestor)
    a_norm = tuple(_norm_component(part) for part in a_tail)

    extra: list[str] = []
    cur = p_anchor
    while True:
        if _same_fs_entry(cur, a_anchor):
            if not a_norm:
                return True
            p_rel = (*reversed(extra), *p_tail)
            if len(p_rel) >= len(a_norm):
                p_norm = tuple(_norm_component(part) for part in p_rel[: len(a_norm)])
                if p_norm == a_norm:
                    return True
        parent = cur.parent
        if parent == cur:
            break
        extra.append(cur.name)
        cur = parent
    return False


def _reject_library_overlap(
    path: Path,
    app_data: Path,
    what: str,
    *,
    include_ancestors: bool = False,
) -> None:
    if _is_within_or_same(path, app_data):
        raise invalid_params(f"{what} must be outside the library folder")
    if include_ancestors and _is_within_or_same(app_data, path):
        raise invalid_params(f"{what} must not contain the library folder")


def _resolve_card(params: Mapping[str, Any], ctx: Context, method: str) -> Path:
    root = _require_test_card(ctx, method)
    raw = p.text(params, "card", None)
    candidate = root if raw is None else Path(raw)
    if candidate.is_symlink():
        raise invalid_params("card must not be a symbolic link")
    card = candidate.resolve()
    if not card.is_relative_to(root):
        raise invalid_params("card must be within the server's test card folder")
    _reject_library_overlap(card, _app_data_root(ctx), "card")
    if not card.is_dir():
        raise invalid_params("the card folder does not exist")
    return card


def _parse_allow_locks(params: Mapping[str, Any]) -> frozenset[int]:
    if "allow_locks" not in params or params["allow_locks"] is None:
        return DEFAULT_ALLOWED_LOCKS
    raw = params["allow_locks"]
    if not isinstance(raw, list):
        raise invalid_params("allow_locks must be a list of lock keys, statuses, or indices")
    return resolve_allowed_locks(raw)


def _resolve_snapshot_file(
    params: Mapping[str, Any], name: str, root: Path, app_data: Path
) -> Path | None:
    raw = p.text(params, name, None)
    if raw is None:
        return None
    candidate = Path(raw)
    if candidate.is_symlink():
        raise invalid_params(f"{name} must not be a symbolic link")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise invalid_params(f"{name} must be within the server's test card folder")
    _reject_library_overlap(resolved, app_data, name)
    if not resolved.is_file():
        raise invalid_params(f"{name} does not exist")
    return resolved


def export_project_rpc(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    """Handle ``export.project``."""

    p.take(
        params,
        {"patterns", "set_name", "project_name"},
        {
            "card",
            "kit",
            "kit_id",
            "bpm",
            "micro_timing",
            "allow_locks",
            "os_version",
            "flex_ram_budget_mb",
        },
    )
    # Validate pure scalar and document params before any filesystem work.
    allow_locks = _parse_allow_locks(params)
    bpm = p.integer(params, "bpm", None, 30, 300)
    micro_timing = p.boolean(params, "micro_timing", False)
    os_version = p.text(params, "os_version", MODWERK_OS_VERSION) or MODWERK_OS_VERSION
    flex_ram_budget_mb = p.number(
        params, "flex_ram_budget_mb", DEFAULT_FLEX_RAM_MB, 0, exclusive_low=True
    )
    assert flex_ram_budget_mb is not None
    if not math.isfinite(flex_ram_budget_mb * 1024 * 1024):
        raise invalid_params("flex_ram_budget_mb is out of range")

    raw_set_name = p.text(params, "set_name", None)
    raw_project_name = p.text(params, "project_name", None)
    assert raw_set_name is not None and raw_project_name is not None
    try:
        set_segment = _segment(raw_set_name, "set name")
        _segment(raw_project_name, "project name")
    except CardWriteError as exc:
        raise invalid_params(str(exc)) from None

    raw_patterns = params["patterns"]
    if not isinstance(raw_patterns, list) or not raw_patterns:
        raise invalid_params("patterns must be a non-empty list of PatternDocument objects")
    docs = [PatternDocument.from_dict(item) for item in raw_patterns]

    kit = params.get("kit")
    kit_id = p.text(params, "kit_id", None)
    if kit_id is not None and kit is not None:
        raise invalid_params("give either kit or kit_id, not both")

    card = _resolve_card(params, ctx, "export.project")
    app_data = _app_data_root(ctx)
    _reject_library_overlap(
        card / set_segment, app_data, "set folder", include_ancestors=True
    )

    kit_dir = None
    if kit_id is not None:
        try:
            kit_dir = find_stored_kit(resolve_app_data(ctx.app_data), kit_id).folder
        except StoredKitNotFound as exc:
            raise RpcError(KIT_NOT_FOUND, data={"detail": str(exc)}) from None
        except LinkedPathError as exc:
            raise RpcError(STORE_ERROR, data={"detail": str(exc)}) from None
        except OSError:
            raise RpcError(
                STORE_ERROR, data={"detail": "the kit library could not be read"}
            ) from None

    try:
        result = export_project(
            docs,
            card,
            raw_set_name,
            raw_project_name,
            kit=kit,
            kit_dir=kit_dir,
            bpm=bpm,
            micro_timing=micro_timing,
            allow_locks=allow_locks,
            os_version=os_version,
            flex_ram_budget_mb=flex_ram_budget_mb,
        )
    except CardWriteError as exc:
        raise invalid_params(str(exc)) from None
    except OSError:
        raise RpcError(STORE_ERROR, data={"detail": "the set could not be written"}) from None
    return result.to_dict()


def preflight_run_rpc(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    """Handle ``preflight.run``."""

    p.take(
        params,
        set(),
        {
            "set_dir",
            "set_name",
            "card",
            "patterns",
            "steps",
            "bpm",
            "bars",
            "banks",
            "custom",
            "allow_locks",
            "parent_listing_before",
            "parent_listing_after",
        },
    )
    root = _require_test_card(ctx, "preflight.run")
    app_data = _app_data_root(ctx)
    has_dir = "set_dir" in params and params["set_dir"] is not None
    has_name = "set_name" in params and params["set_name"] is not None
    if has_dir == has_name:
        raise invalid_params("give either set_dir or set_name")
    if has_dir:
        if "card" in params and params["card"] is not None:
            raise invalid_params("card cannot be combined with set_dir")
        raw_dir = p.text(params, "set_dir", None)
        assert raw_dir is not None
        candidate = Path(raw_dir)
        if candidate.is_symlink():
            raise invalid_params("set_dir must not be a symbolic link")
        target = candidate.resolve()
        if not target.is_relative_to(root) or target == root or _same_fs_entry(target, root):
            raise invalid_params("set_dir must be a set folder inside the server's test card")
        _reject_library_overlap(target, app_data, "set_dir", include_ancestors=True)
        if not target.is_dir():
            raise invalid_params("set_dir does not exist")
    else:
        card = _resolve_card(params, ctx, "preflight.run")
        raw_name = p.text(params, "set_name", None)
        assert raw_name is not None
        try:
            segment = _segment(raw_name, "set name")
        except CardWriteError as exc:
            raise invalid_params(str(exc)) from None
        candidate = card / segment
        if candidate.is_symlink():
            raise invalid_params("set folder must not be a symbolic link")
        target = candidate.resolve()
        if not target.is_relative_to(root):
            raise invalid_params("set folder does not exist inside the test card")
        _reject_library_overlap(target, app_data, "set folder", include_ancestors=True)
        if not target.is_dir():
            raise invalid_params("set folder does not exist inside the test card")

    patterns = p.integer(params, "patterns", 1, 1, 16)
    steps = p.integer(params, "steps", 64, 1, 64)
    bpm = p.integer(params, "bpm", 165, 30, 300)
    bars = p.integer(params, "bars", 4)
    banks = p.integer(params, "banks", 1, 1, 16)
    custom = p.boolean(params, "custom", False)
    allow_locks = _parse_allow_locks(params)
    assert patterns is not None and steps is not None and bpm is not None
    assert bars is not None and banks is not None

    expect = Expectations(
        patterns=patterns,
        steps=steps,
        bpm=bpm,
        bars=bars,
        banks=banks,
        custom=custom,
        allowed_locks=allow_locks,
    )
    before = _resolve_snapshot_file(params, "parent_listing_before", root, app_data)
    after = _resolve_snapshot_file(params, "parent_listing_after", root, app_data)
    report = check_set(
        target,
        parent_listing_before=before,
        parent_listing_after=after,
        expect=expect,
    )

    observed = sorted(report.observed_locks)
    return {
        "passed": report.passed,
        "listing_passed": not report.listing,
        "project_passed": not report.project,
        "parent_passed": not report.parent,
        "listing": list(report.listing),
        "project": list(report.project),
        "parent": list(report.parent),
        "files": len(report.hashes),
        "hashes": dict(sorted(report.hashes.items())),
        "slots": {str(slot): path for slot, path in sorted(report.slots.items())},
        "project_slots": {
            project: {str(slot): path for slot, path in sorted(slots.items())}
            for project, slots in sorted(report.project_slots.items())
        },
        "allowed_locks": sorted(expect.allowed_locks),
        "observed_locks": [
            {
                "index": idx,
                "key": LOCK_ENTRIES_BY_INDEX[idx].key,
                "label": LOCK_ENTRIES_BY_INDEX[idx].label,
                "status": LOCK_ENTRIES_BY_INDEX[idx].status,
                "preview_only": LOCK_ENTRIES_BY_INDEX[idx].preview_only,
            }
            for idx in observed
        ],
        "preview_only_locks": [
            LOCK_ENTRIES_BY_INDEX[idx].key for idx in report.preview_only_locks
        ],
    }
