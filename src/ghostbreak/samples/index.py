"""Build a private JSON index of a one-shot pool without converting audio."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from ghostbreak.samples.audio import UnsupportedAudio, probe
from ghostbreak.samples.manifest import sha256_file

DEFAULT_INDEX = Path("data/private/sample-index.json")
DEFAULT_OVERRIDES = Path("data/private/sample-labels.json")
_EXTENSIONS = {".wav", ".wave", ".aif", ".aiff", ".aifc"}
_CUES = {
    "kick": {"kick", "kicks", "bd", "bassdrum", "bassdrums"},
    "snare": {"snare", "snares", "sd"},
    "hat": {"hat", "hats", "hihat", "hihats", "hh", "ch", "oh", "chh", "ohh"},
    "perc": {
        "perc", "percs", "percussion", "clap", "claps", "rim", "rims",
        "rimshot", "rimshots", "shaker", "shakers", "tom", "toms",
    },
}
_CLASSES = (*_CUES, "other")


def _cue(name: str) -> str | None:
    # Digits and underscores separate words too, so BD01 and kit_SD both work.
    words = re.findall(r"[^\W\d_]+", name.casefold())
    tokens = set(words)
    if re.search(r"\bbass drums?\b", " ".join(words)):
        tokens.add("bassdrum")
    matches = [label for label, cues in _CUES.items() if tokens & cues]
    return matches[0] if len(matches) == 1 else None


def _classify(relative: Path, pool_name: str) -> tuple[str, str]:
    for folder in (*reversed(relative.parts[:-1]), pool_name):
        if label := _cue(folder):
            return label, "folder"
    if label := _cue(relative.stem):
        return label, "filename"
    return "other", "unclassified"


def _sources(folder: Path) -> Iterator[Path]:
    for path in folder.iterdir():
        if path.is_symlink() or path.name.startswith("._"):
            continue
        if path.is_dir():
            yield from _sources(path)
        elif path.suffix.casefold() in _EXTENSIONS and path.is_file():
            yield path


def _load_overrides(path: Path) -> dict[str, str]:
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(labels, dict):
        raise ValueError("overrides must be a JSON object mapping paths to labels")
    for key, label in labels.items():
        if label not in _CLASSES:
            raise ValueError(f"invalid label for {key!r}, expected one of {_CLASSES}")
    return labels


def _build_index(pool: Path, overrides: dict[str, str]) -> list[dict[str, str | int]]:
    """Return one row per source, sorted by pool-relative path."""

    rows = []
    for source in sorted(_sources(pool), key=Path.as_posix):
        relative = source.relative_to(pool)
        key = relative.as_posix()
        try:
            info = probe(source)
        except UnsupportedAudio as exc:
            raise UnsupportedAudio(f"{key}: {exc}") from exc
        if key in overrides:
            label, origin = overrides[key], "override"
        else:
            label, origin = _classify(relative, pool.name)
        rows.append(
            {
                "path": key,
                "class": label,
                "class_source": origin,
                "sample_rate": info.sample_rate,
                "bit_depth": info.bits,
                "channels": info.channels,
                "frames": info.frames,
                "sha256": sha256_file(source),
            }
        )
    unused = overrides.keys() - {row["path"] for row in rows}
    if unused:
        raise ValueError(f"override path missing from pool: {min(unused)!r}")
    return rows


def _check_output(output: Path, pool: Path, labels: Path) -> None:
    if output.suffix.casefold() != ".json" or output.is_symlink():
        raise ValueError("output must be a .json file, never a symlink")
    if output.is_relative_to(pool):
        raise ValueError("output must be outside the source pool")
    for path in {labels, DEFAULT_OVERRIDES}:
        if output == path.resolve() or (
            output.exists() and path.exists() and output.samefile(path)
        ):
            raise ValueError("output must be separate from overrides")


def _write_index(output: Path, rows: list[dict[str, str | int]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    )
    try:
        with temporary:
            json.dump(rows, temporary, indent=2, ensure_ascii=False)
            temporary.write("\n")
        Path(temporary.name).replace(output)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-index", description="Index a private one-shot pool."
    )
    parser.add_argument("pool", type=Path, help="directory of one-shots to scan recursively")
    parser.add_argument(
        "--overrides", type=Path, help=f"label JSON (default {DEFAULT_OVERRIDES} if present)"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_INDEX, help=f"index JSON (default {DEFAULT_INDEX})"
    )
    args = parser.parse_args(argv)
    try:
        pool = args.pool.resolve()
        output = args.output.parent.resolve() / args.output.name
        labels = args.overrides or DEFAULT_OVERRIDES
        _check_output(output, pool, labels)
        overrides = _load_overrides(labels) if args.overrides or labels.exists() else {}
        rows = _build_index(pool, overrides)
        _write_index(output, rows)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ghostbreak-index: {exc}", file=sys.stderr)
        return 2

    counts = Counter(row["class"] for row in rows)
    print(" ".join(f"{label}={counts[label]}" for label in _CLASSES))
    for row in rows:
        if row["class_source"] == "unclassified":
            print(f"unclassified: {row['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
