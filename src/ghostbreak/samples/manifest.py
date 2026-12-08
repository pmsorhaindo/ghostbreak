"""SHA-256 manifests for source samples.

The importer records a manifest before it writes any copy and checks it
again afterwards. Source files are only ever opened for reading.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

# One-shots and loops in the library survey were seconds long. Refuse a
# pathological file before hashing or decoding it.
MAX_SOURCE_BYTES = 512 * 1024 * 1024


class SourceIntegrityError(RuntimeError):
    """A source file's size or SHA-256 changed during import."""


@dataclass(frozen=True)
class SourceRecord:
    """One source file, identified by its resolved path and its bytes."""

    path: Path
    sha256: str
    size: int


def sha256_file(path: Path) -> str:
    """Hash ``path`` by reading it. The file is not opened for writing."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(paths: list[Path]) -> tuple[SourceRecord, ...]:
    """Hash each distinct existing file once, in first-seen order."""

    records: list[SourceRecord] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        size = resolved.stat().st_size
        if size > MAX_SOURCE_BYTES:
            raise UnsupportedSource(
                f"{resolved.name} is {size} bytes; the importer stops at "
                f"{MAX_SOURCE_BYTES} bytes"
            )
        if size == 0:
            raise UnsupportedSource(f"{resolved.name} is empty")
        records.append(
            SourceRecord(path=resolved, sha256=sha256_file(resolved), size=size)
        )
    return tuple(records)


def verify_manifest(manifest: tuple[SourceRecord, ...]) -> None:
    """Re-read each source and raise if its bytes or size changed."""

    for record in manifest:
        if not record.path.is_file():
            raise SourceIntegrityError(
                f"{record.path.name} is missing after import"
            )
        size = record.path.stat().st_size
        digest = sha256_file(record.path)
        if size != record.size or digest != record.sha256:
            raise SourceIntegrityError(
                f"{record.path.name} changed during import "
                f"(sha256 {record.sha256} -> {digest})"
            )


class UnsupportedSource(ValueError):
    """A source path cannot be imported."""
