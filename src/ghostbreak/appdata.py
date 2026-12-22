"""The app-data folder and small private-JSON helpers (#147).

Sample-source config, the descriptor cache, stored kits, kit ratings and
learned kit weights live under one app-data folder outside the repository::

    <app_data>/sample-sources.json       configured sample roots
    <app_data>/sample-features.json      descriptor cache from the last scans
    <app_data>/feature-calibration.json  library percentiles
    <app_data>/kits/<kit-id>/            stored kits
    <app_data>/kit-learning/             ratings log and learned weights
    <app_data>/patterns/<pattern-id>/    stored patterns (#150)
    <app_data>/ratings/                  pattern, kit and combination ratings (#150)

The folder is, in order: an explicit argument, ``$GHOSTBREAK_APP_DATA``, then
the platform's per-user data folder. Nothing is created until something is
written.

Kits and learning files are reached through :class:`Folder`, which holds the
directory open and refuses symlinks. A link planted at ``kits`` or
``kit-learning`` therefore cannot redirect a write or a delete. It needs
``dir_fd`` support, so macOS or Linux.
"""

from __future__ import annotations

import errno
import json
import math
import os
import secrets
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

APP_DATA_ENV = "GHOSTBREAK_APP_DATA"
APP_FOLDER = "ghostbreak"


def default_app_data(home: Path | None = None) -> Path:
    """The per-user data folder for this platform."""

    base = Path.home() if home is None else Path(home)
    if sys.platform == "darwin":
        return base / "Library" / "Application Support" / APP_FOLDER
    if sys.platform == "win32":
        roaming = os.environ.get("APPDATA")
        return (Path(roaming) if roaming else base / "AppData" / "Roaming") / APP_FOLDER
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else base / ".local" / "share") / APP_FOLDER


def resolve_app_data(app_data: str | Path | None = None) -> Path:
    """Return the absolute app-data folder without creating it."""

    chosen = app_data or os.environ.get(APP_DATA_ENV) or default_app_data()
    return Path(chosen).expanduser().resolve()


class UnsafePath(OSError):
    """An entry is a symlink, or not the kind of file it should be.

    The message never contains the path.
    """


_FOLDER_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
# O_NONBLOCK: opening a FIFO must fail the regular-file check, not hang.
_FILE_FLAGS = (
    getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
)


class Folder:
    """A directory held open, with operations on its direct entries.

    Every operation is relative to the open directory and none follows a
    symlink, so replacing a parent folder afterwards does not redirect it.
    Folders are created owner-only (0700) and files too (0600).
    """

    def __init__(self, path: Path, descriptor: int) -> None:
        self.path = path
        self._fd = descriptor

    def __enter__(self) -> Folder:
        return self

    def __exit__(self, *exc: object) -> None:
        os.close(self._fd)

    def child(self, name: str, *, create: bool = False) -> Folder:
        """Open a subfolder. ``create`` makes it if needed and keeps it private."""

        _check_entry(name)
        if create:
            try:
                os.mkdir(name, 0o700, dir_fd=self._fd)
            except FileExistsError:
                pass
        descriptor = _open(name, _FOLDER_FLAGS, dir_fd=self._fd)
        folder = Folder(self.path / name, descriptor)
        if create and os.fstat(descriptor).st_mode & 0o077:
            try:
                os.fchmod(descriptor, 0o700)
            except OSError:
                os.close(descriptor)
                raise
        return folder

    def make_temporary(self, prefix: str) -> str:
        """Create an empty private subfolder and return its name."""

        name = prefix + secrets.token_hex(8)
        os.mkdir(name, 0o700, dir_fd=self._fd)
        return name

    def names(self) -> list[str]:
        return sorted(os.listdir(self._fd))

    def exists(self, name: str) -> bool:
        """True for any entry, including a dangling symlink."""

        return self._mode(name) is not None

    def is_folder(self, name: str) -> bool:
        """True for a real directory, not a link to one."""

        mode = self._mode(name)
        return mode is not None and stat.S_ISDIR(mode)

    def read(self, name: str, limit: int | None = None) -> bytes:
        """Read a regular file of at most ``limit`` bytes."""

        _check_entry(name)
        descriptor = _open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=self._fd)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePath("an entry is not a regular file")
            if limit is None:
                return handle.read()
            payload = handle.read(limit + 1) if info.st_size <= limit else None
        if payload is None or len(payload) > limit:
            raise UnsafePath("a file is larger than allowed")
        return payload

    def write_new(self, name: str, payload: bytes) -> None:
        """Create a private file. Fails when anything has this name already."""

        _check_entry(name)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS
        with os.fdopen(_open(name, flags, 0o600, dir_fd=self._fd), "wb") as handle:
            handle.write(payload)

    def write_json(self, name: str, payload: Any, *, indent: int | None = 2) -> None:
        """Atomically write a private JSON file."""

        mode = self._mode(name)
        if mode is not None and stat.S_ISLNK(mode):
            raise ValueError(f"refusing to write {name} through a symlink")
        text = json.dumps(
            payload,
            indent=indent,
            separators=(",", ":") if indent is None else None,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        temporary = f".tmp-{secrets.token_hex(8)}"
        try:
            self.write_new(temporary, text.encode("utf-8") + b"\n")
            os.replace(temporary, name, src_dir_fd=self._fd, dst_dir_fd=self._fd)
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=self._fd)
            except FileNotFoundError:
                pass
            raise

    def append_line(self, name: str, line: str) -> None:
        """Append one line to a private log, creating it if needed.

        A log with a second hard link is refused: the other name may be a
        source sample, and nothing else tells the two apart.
        """

        _check_entry(name)
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | _FILE_FLAGS
        with os.fdopen(_open(name, flags, 0o600, dir_fd=self._fd), "a+b") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePath("an entry is not a regular file")
            if info.st_nlink > 1:
                raise UnsafePath("a log has more than one hard link")
            if info.st_mode & 0o077:
                os.fchmod(handle.fileno(), 0o600)
            # A write cut short leaves no newline; do not glue this line to it.
            if handle.seek(0, 2):
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    line = "\n" + line
            handle.write(line.encode("utf-8") + b"\n")

    def rename(self, name: str, target: Folder, new_name: str) -> None:
        """Move an entry into ``target``. A symlink is moved, not followed."""

        _check_entry(name)
        _check_entry(new_name)
        os.rename(name, new_name, src_dir_fd=self._fd, dst_dir_fd=target._fd)

    def remove_tree(self, name: str) -> None:
        """Delete a subfolder and everything in it, without following links."""

        _check_entry(name)
        shutil.rmtree(name, dir_fd=self._fd)

    def _mode(self, name: str) -> int | None:
        _check_entry(name)
        try:
            return os.stat(name, dir_fd=self._fd, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return None


def open_folder(base: Path, *parts: str, create: bool = False) -> Folder:
    """Open ``base/part/...``, refusing a symlink at any of the parts.

    ``base`` must already be resolved. ``create`` makes what is missing.
    """

    if create:
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = Folder(base, _open(base, _FOLDER_FLAGS))
    for part in parts:
        with folder:
            inner = folder.child(part, create=create)
        folder = inner
    return folder


def _check_entry(name: str) -> None:
    if name in {"", ".", ".."} or "/" in name or "\0" in name:
        raise UnsafePath("an entry name must be a single path component")


def _open(path: str | Path, flags: int, mode: int = 0o600, *, dir_fd: int | None = None) -> int:
    try:
        return os.open(path, flags, mode, dir_fd=dir_fd)
    except OSError as exc:
        # What O_NOFOLLOW and O_DIRECTORY report for a link or a wrong type.
        if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.EISDIR}:
            raise UnsafePath("an entry is a symlink or has the wrong type") from None
        raise


def parse_json(text: str | bytes) -> Any:
    """Strict JSON: any malformed document, NaN or infinity is a ``ValueError``."""

    def constant(name: str) -> Any:
        raise ValueError(f"{name} is not valid JSON")

    def number(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("number is out of range")
        return value

    try:
        return json.loads(text, parse_constant=constant, parse_float=number)
    except RecursionError:
        raise ValueError("JSON is nested too deeply") from None


def is_finite_number(value: Any) -> bool:
    """True for an int or float that is a usable finite float. Not for booleans."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer beyond the float range
        return False


def read_json(path: Path) -> Any:
    """Load ``path``, or ``None`` when it does not exist."""

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return parse_json(text)


def write_json(path: Path, payload: Any, *, indent: int | None = 2) -> Path:
    """Atomically write ``payload``. The file is readable by its owner only."""

    with open_folder(path.parent.resolve(), create=True) as folder:
        folder.write_json(path.name, payload, indent=indent)
    return path


__all__ = [
    "APP_DATA_ENV",
    "Folder",
    "UnsafePath",
    "default_app_data",
    "is_finite_number",
    "open_folder",
    "parse_json",
    "read_json",
    "resolve_app_data",
    "write_json",
]
