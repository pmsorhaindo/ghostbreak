"""Containment check for files kept below one trusted folder (#150).

Checking only the last component of a path is not enough: with
``<app_data>/patterns`` linked elsewhere, ``patterns/<id>`` looks like a plain
folder while every read, write and delete lands outside. :func:`contained`
checks each component below the trusted root, and callers use the path it
returns.
"""

from __future__ import annotations

from pathlib import Path


class LinkedPathError(OSError):
    """A path below a trusted folder leaves it. Messages hold no absolute path."""


def contained(root: Path, *names: str) -> Path:
    """Return ``root/names...`` when nothing below ``root`` is a link.

    ``root`` is trusted and may itself be a link. The target need not exist.
    Each name must be a single path component.
    """

    base = root.resolve()
    path = base
    for name in names:
        if name in ("", ".", "..") or Path(name).name != name:
            raise LinkedPathError("expected a plain file or folder name")
        path = path / name
        if path.is_symlink():
            raise LinkedPathError(f"{'/'.join(names)} is reached through a link")
    # Also catches redirections is_symlink() does not report, such as junctions.
    if not path.resolve().is_relative_to(base):
        raise LinkedPathError(f"{'/'.join(names)} is outside its folder")
    return path


__all__ = ["LinkedPathError", "contained"]
