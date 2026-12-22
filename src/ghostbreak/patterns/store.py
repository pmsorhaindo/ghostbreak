"""Persistent pattern library under the app-data folder (#150).

Each pattern has a folder named after its PatternDocument id::

    <app_data>/patterns/<pattern-id>/pattern.json

The file holds the document and when it was first saved. Names, family and
genre come from the document's ``meta``, so there is one copy of each fact.
Saving the same document again keeps its original ``created_at``.

Deleting removes only that pattern's own folder. Ids are checked before they
become paths, and a link anywhere below app data is refused, including the
``patterns`` folder itself, so nothing else can be reached.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ghostbreak.appdata import resolve_app_data, write_json
from ghostbreak.contained import contained
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.ratings import utc_timestamp

PATTERNS_FOLDER = "patterns"
PATTERN_FILE = "pattern.json"
STORE_SCHEMA = "ghostbreak.stored-pattern/1"


class PatternStoreError(ValueError):
    """A stored pattern is unreadable. Messages never include a filesystem path."""


class PatternNotFound(PatternStoreError):
    """No stored pattern or family has this id."""


def check_pattern_id(pattern_id: object) -> str:
    """Return ``pattern_id`` when it is a 64-digit lowercase hex digest."""

    if (
        not isinstance(pattern_id, str)
        or len(pattern_id) != 64
        or any(c not in "0123456789abcdef" for c in pattern_id)
    ):
        raise PatternStoreError("pattern_id must be a 64-digit lowercase hex digest")
    return pattern_id


@dataclass(frozen=True)
class StoredPattern:
    """One saved document and when it was first saved."""

    document: PatternDocument
    created_at: str

    @property
    def pattern_id(self) -> str:
        return self.document.id

    def _text(self, key: str) -> str | None:
        value = self.document.meta.get(key)
        return value if isinstance(value, str) and value else None

    @property
    def name(self) -> str:
        return self._text("name") or self.pattern_id[:12]

    @property
    def family_id(self) -> str | None:
        return self._text("family_id")

    @property
    def order(self) -> int:
        """Position inside the family. Patterns without one sort first."""

        value = self.document.meta.get("bank_order_hint")
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    def summary(self) -> dict[str, Any]:
        """The metadata a browser needs, without the document."""

        return {
            "pattern_id": self.pattern_id,
            "name": self.name,
            "family_id": self.family_id,
            "variation_label": self._text("variation_label"),
            "variation_role": self._text("variation_role"),
            "bank_order_hint": self.order,
            "genre": self._text("genre"),
            "subgenre": self._text("subgenre"),
            "fill": self._text("fill"),
            "style": self.document.style,
            "bpm": self.document.bpm_hint,
            "seed": self.document.provenance.seed,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class StoredFamily:
    """The saved members of one family, in bank order."""

    family_id: str
    patterns: tuple[StoredPattern, ...]

    def summary(self) -> dict[str, Any]:
        first = self.patterns[0]
        details = first.summary()
        return {
            "family_id": self.family_id,
            "name": first._text("family_name") or self.family_id,
            "genre": details["genre"],
            "subgenre": details["subgenre"],
            "bpm": details["bpm"],
            "seed": details["seed"],
            "created_at": min(pattern.created_at for pattern in self.patterns),
            "count": len(self.patterns),
        }


@dataclass(frozen=True)
class PatternListing:
    """Every readable pattern, plus the ids of folders that could not be read."""

    patterns: tuple[StoredPattern, ...]
    unreadable: tuple[str, ...] = ()

    def families(self) -> tuple[StoredFamily, ...]:
        groups: dict[str, list[StoredPattern]] = {}
        for pattern in self.patterns:
            if pattern.family_id is not None:
                groups.setdefault(pattern.family_id, []).append(pattern)
        return tuple(
            StoredFamily(
                family_id, tuple(sorted(members, key=lambda p: (p.order, p.pattern_id)))
            )
            for family_id, members in groups.items()
        )


class PatternStore:
    """Save, list, load and delete patterns below one app-data folder."""

    def __init__(self, app_data: str | Path | None = None) -> None:
        self.app_data = resolve_app_data(app_data)

    @property
    def root(self) -> Path:
        """The library folder. Raises when it is a link, so check it on each use."""

        return contained(self.app_data, PATTERNS_FOLDER)

    def save(self, documents: Iterable[PatternDocument]) -> tuple[StoredPattern, ...]:
        """Save all ``documents``, or none of the new ones if any write fails."""

        documents = tuple(documents)
        if not all(isinstance(doc, PatternDocument) for doc in documents):
            raise TypeError("documents must be PatternDocuments")
        now = utc_timestamp()
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        saved: list[StoredPattern] = []
        created: list[Path] = []
        try:
            for doc in documents:
                folder = root / doc.id
                if folder.is_symlink():
                    raise PatternStoreError("refusing to write through a symlink")
                try:
                    created_at = self.load(doc.id).created_at
                except PatternStoreError:
                    created_at = now
                if not folder.exists():
                    folder.mkdir()
                    created.append(folder)
                record = StoredPattern(doc, created_at)
                write_json(
                    folder / PATTERN_FILE,
                    {
                        "schema": STORE_SCHEMA,
                        "created_at": created_at,
                        "document": doc.to_dict(),
                    },
                )
                saved.append(record)
        except BaseException:
            for folder in created:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        return tuple(saved)

    def load(self, pattern_id: str) -> StoredPattern:
        folder = self._folder(pattern_id)
        try:
            path = contained(folder, PATTERN_FILE)
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["schema"] != STORE_SCHEMA or not isinstance(data["created_at"], str):
                raise ValueError("unsupported record")
            document = PatternDocument.from_dict(data["document"])
            if document.id != pattern_id:
                raise ValueError("document does not match its folder")
        except (OSError, ValueError, TypeError, KeyError):
            raise PatternStoreError(f"stored pattern {pattern_id} is unreadable") from None
        return StoredPattern(document, data["created_at"])

    def list(self) -> PatternListing:
        """Read every pattern: newest first, families together in bank order."""

        patterns: list[StoredPattern] = []
        unreadable: list[str] = []
        root = self.root
        for entry in sorted(root.iterdir()) if root.is_dir() else ():
            try:
                patterns.append(self.load(check_pattern_id(entry.name)))
            except PatternNotFound:
                continue
            except PatternStoreError:
                # Report damaged patterns; ignore files that are not ours.
                if len(entry.name) == 64:
                    unreadable.append(entry.name)
        patterns.sort(key=lambda p: (p.family_id or "", p.order, p.pattern_id))
        patterns.sort(key=lambda p: p.created_at, reverse=True)
        return PatternListing(tuple(patterns), tuple(unreadable))

    def family(self, family_id: str) -> StoredFamily:
        for family in self.list().families():
            if family.family_id == family_id:
                return family
        raise PatternNotFound("no stored family has this id")

    def delete(self, pattern_id: str) -> None:
        """Delete one pattern's folder. An unreadable pattern can be deleted too."""

        shutil.rmtree(self._folder(pattern_id))

    def delete_family(self, family_id: str) -> tuple[str, ...]:
        """Delete every saved member of a family and return their ids."""

        deleted = tuple(pattern.pattern_id for pattern in self.family(family_id).patterns)
        for pattern_id in deleted:
            self.delete(pattern_id)
        return deleted

    def _folder(self, pattern_id: str) -> Path:
        folder = self.root / check_pattern_id(pattern_id)
        if folder.is_symlink() or not folder.is_dir():
            raise PatternNotFound(f"no stored pattern {pattern_id}")
        return folder
