"""The app-data folder and small private-JSON helpers (#147).

Sample-source config, the descriptor cache, stored kits, kit ratings and
learned kit weights live under one app-data folder outside the repository::

    <app_data>/sample-sources.json       configured sample roots
    <app_data>/sample-features.json      descriptor cache from the last scans
    <app_data>/feature-calibration.json  library percentiles
    <app_data>/kits/<kit-id>/            stored kits
    <app_data>/kit-learning/             ratings log and learned weights

The folder is, in order: an explicit argument, ``$GHOSTBREAK_APP_DATA``, then
the platform's per-user data folder. Nothing is created until something is
written.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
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


def read_json(path: Path) -> Any:
    """Load ``path``, or ``None`` when it does not exist."""

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return json.loads(text)


def write_json(path: Path, payload: Any, *, indent: int | None = 2) -> Path:
    """Atomically write ``payload``. The file is readable by its owner only."""

    if path.is_symlink():
        raise ValueError(f"refusing to write {path.name} through a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
    )
    try:
        with temporary:
            json.dump(
                payload,
                temporary,
                indent=indent,
                separators=(",", ":") if indent is None else None,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            temporary.write("\n")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return path


__all__ = [
    "APP_DATA_ENV",
    "default_app_data",
    "read_json",
    "resolve_app_data",
    "write_json",
]
