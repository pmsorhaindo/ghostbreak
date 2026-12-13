"""Exercise the reference checks with synthetic data only."""

import hashlib
from pathlib import Path

import pytest

from ghostbreak.project.bank import blank_arrangement

from project_reference import REFERENCE_HASHES, assert_matches_reference


def test_ci_checks_generated_hash_without_local_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")
    monkeypatch.delenv("GHOSTBREAK_REFERENCE_DIR", raising=False)
    name = "blank-project-arrangement"
    generated = blank_arrangement()
    try:
        assert_matches_reference(name, generated)
        with pytest.raises(AssertionError, match=f"{name} generated SHA-256 mismatch"):
            assert_matches_reference(name, generated[:-1])
    except pytest.skip.Exception:
        pytest.fail("Missing private files must never skip the generated hash check in CI")


def test_optional_local_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "synthetic"
    data = b"example"
    monkeypatch.setitem(REFERENCE_HASHES, name, hashlib.sha256(data).hexdigest())
    monkeypatch.setenv("GHOSTBREAK_REFERENCE_DIR", str(tmp_path))
    assert_matches_reference(name, data)

    reference = tmp_path / name
    reference.write_bytes(data)
    assert_matches_reference(name, data)

    reference.write_bytes(b"changed")
    with pytest.raises(AssertionError, match="synthetic local reference SHA-256 mismatch"):
        assert_matches_reference(name, data)
