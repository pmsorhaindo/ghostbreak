"""Where mined pools may be written. Messages never repeat a path."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

PRIVATE_DIR = Path("data", "private")


def private_root() -> Path:
    """Return ``data/private`` of the enclosing checkout, resolved except for itself.

    ``.gitignore`` anchors ``/data/private/`` at the repository root, so a
    folder of that name further down is not ignored. Outside a checkout the
    working directory takes the place of the repository root.
    """

    here = Path.cwd().resolve()
    top = next((folder for folder in (here, *here.parents) if (folder / ".git").exists()), here)
    return top / PRIVATE_DIR


def private_json(path: str | Path) -> Path:
    """Resolve an output path, or raise ``ValueError`` unless it is JSON in the private root.

    Nothing is created. Symlinked folders are followed first, so a link that
    leaves the root is refused, as is a root that is itself a link.
    """

    given = Path(path)
    try:
        target = given.parent.resolve() / given.name
        root = private_root()
        inside = target.is_relative_to(root) and root.resolve() == root
    except RuntimeError:  # A symlink loop, before Python 3.13.
        raise ValueError("output folder cannot be resolved") from None
    if target.suffix.casefold() != ".json" or target.is_symlink():
        raise ValueError("output must be a .json file, never a symlink")
    if not inside:
        raise ValueError("output must be under data/private/ at the repository root")
    return target


def file_identity(path: Path) -> tuple[int, int]:
    """Device and inode: equal for one file under any spelling, link or folder argument."""

    status = path.stat()
    return status.st_dev, status.st_ino


def is_inside(target: Path, folders: Iterable[Path]) -> bool:
    """Whether ``target`` would land in one of ``folders``, compared by identity.

    A case-insensitive volume accepts several spellings of one folder, which
    comparing names would miss.
    """

    sources = {file_identity(folder) for folder in folders}
    for parent in target.parents:
        try:
            if file_identity(parent) in sources:
                return True
        except (FileNotFoundError, NotADirectoryError):
            continue  # Not created yet, so it cannot be a source.
    return False
