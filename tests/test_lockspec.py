"""lockspec.py must stay in step with docs/research/parameter-locks.md (#101)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ghostbreak.project import bank, plocks, samplelocks
from ghostbreak.project.lockregistry import LOCK_ENTRIES, lock_registry
from ghostbreak.project.lockspec import (
    INFERRED,
    KNOWN,
    LOCK_SPECS,
    UNKNOWN,
    LockSpec,
    LockStatus,
    lock_spec,
    lock_status,
    record_facts,
)

DOC = Path(__file__).resolve().parents[1] / "docs" / "research" / "parameter-locks.md"
ROW = re.compile(r"^\|\s*(\d+)\s*\|(.*)\|\s*$")


def _plain(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _doc_rows() -> list[tuple[int, list[str]]]:
    rows = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        match = ROW.match(line)
        if match and len(match.group(2).split("|")) == 5:
            rows.append((int(match.group(1)), [_plain(c) for c in match.group(2).split("|")]))
    return rows


def test_doc_table_has_one_row_per_index() -> None:
    assert [index for index, _ in _doc_rows()] == list(range(32))


def test_specs_match_doc_table() -> None:
    rows = _doc_rows()
    assert len(LOCK_SPECS) == len(rows) == 32
    for spec, (index, cells) in zip(LOCK_SPECS, rows):
        page, parameter, status, source, rng = cells
        assert spec == LockSpec(
            index, page, parameter, LockStatus(status), source, rng
        ), f"index {index} differs from the doc table"


def test_statuses_follow_the_issue() -> None:
    assert lock_status(31) is KNOWN
    assert lock_status(15) is INFERRED
    assert {i for i in range(32) if lock_status(i) is INFERRED} == set(range(17))
    assert {i for i in range(32) if lock_status(i) is UNKNOWN} == set(range(17, 31))
    assert [i for i in range(32) if lock_status(i) is KNOWN] == [31]
    assert "writer-assumed" in lock_spec(15).parameter


def test_lock_spec_rejects_bad_index() -> None:
    for bad in (-1, 32, "0", None):
        with pytest.raises(ValueError):
            lock_spec(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LockSpec(32, "p", "x", UNKNOWN, "s", "r")
    with pytest.raises(TypeError):
        LockSpec(0, "p", "x", "known", "s", "r")  # type: ignore[arg-type]


def test_record_facts_match_doc_and_writer() -> None:
    facts = record_facts()
    assert facts["base"] == bank.PLOCK_BASE == 98
    assert facts["stride"] == bank.PLOCK_STRIDE == 32
    assert facts["steps"] == bank.PLOCK_STEPS
    assert facts["unlocked"] == plocks.PLOCK_DISABLED == 0xFF
    assert facts["trig_mask_offset"] == bank.TRIG_MASK == 9
    assert facts["sample_lock_index"] == samplelocks.SAMPLE_LOCK_INDEX == 31
    assert facts["sample_lock_encoding"] == "slot - 1"
    text = DOC.read_text(encoding="utf-8")
    assert "audio track + 98 + 32 × (step − 1)" in text
    assert "`0xFF` means unlocked" in text
    assert "sample-trig mask at +9" in text
    assert "stored `slot − 1` at 31" in " ".join(text.split())


def test_registry_is_built_from_specs() -> None:
    result = lock_registry()
    assert result["record"] == record_facts()
    assert result["counts"] == {"known": 1, "inferred": 17, "unknown": 14}
    assert len(LOCK_ENTRIES) == 32
    for spec, entry in zip(LOCK_SPECS, LOCK_ENTRIES):
        assert (entry.index, entry.page, entry.label, entry.status, entry.source) == (
            spec.index,
            spec.page,
            spec.parameter,
            spec.status.value,
            spec.source,
        )
        expected_range = (
            "0-64 written, 64 = 0 dB assumed" if spec.index == 15 else spec.range
        )
        assert entry.range == expected_range
    json.dumps(result)


def test_registry_is_documented() -> None:
    rpc_doc = (DOC.parents[1] / "rpc.md").read_text(encoding="utf-8")
    assert "research/parameter-locks.md" in rpc_doc
    assert "lockspec" in rpc_doc


def test_writer_bindings_are_unchanged() -> None:
    writers = {entry.index: entry.writer for entry in LOCK_ENTRIES}
    assert writers[15] == "velocity"
    assert writers[31] == "sample-lock"
    assert writers[30] == "none"
    assert {w for i, w in writers.items() if i not in (15, 30, 31)} == {"raw-plock"}
