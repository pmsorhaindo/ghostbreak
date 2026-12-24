"""A synthetic sample library on disk for the kit store, learning and RPC tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ghostbreak.samples import sources
from ghostbreak.samples.audio import encode_aiff, encode_wav
from ghostbreak.samples.convert import quantize_pcm
from ghostbreak.samples.sources import SampleSource, ScanResult, save_sources, scan_sources
from ghostbreak.samples.synth import render_voice

VOICE_FOLDERS = {
    "kick": "Kicks",
    "snare": "Snares",
    "closed_hat": "Hats",
    "open_hat": "Hats",
    "clap": "Claps",
    "rim": "Percussion",
}
FAMILIES = ("dark-lofi", "bright-clean")


# Rows measured so far in this process, by file digest and the other inputs.
_measured: dict[tuple[Any, ...], dict[str, Any]] = {}


@lru_cache(maxsize=256)
def _voice_bytes(voice: str, seed: int, family: str, repeats: int, aiff: bool) -> bytes:
    """One encoded voice. It depends only on the arguments, so render it once."""

    samples = np.tile(render_voice(voice, seed, family), (repeats, 1))
    pcm = quantize_pcm(samples, 24, dither=False, rng=np.random.default_rng(0))
    return (encode_aiff if aiff else encode_wav)(pcm, 44100, 24)


@contextmanager
def reused_measurements() -> Iterator[None]:
    """Let fixture scans measure identical audio once per test process.

    Only the pure descriptor step is reused. The scan itself still walks, reads,
    decodes, hashes, calibrates and saves. Use it for setup, not for a scan under test.
    """

    build = sources._build_feature_row

    def reuse(**kwargs: Any) -> dict[str, Any]:
        # The samples follow from the digest; everything else is part of the key.
        key = tuple((name, repr(kwargs[name])) for name in sorted(kwargs) if name != "samples")
        if key not in _measured:
            _measured[key] = build(**kwargs)
        return deepcopy(_measured[key])

    with patch.object(sources, "_build_feature_row", reuse):
        yield


def write_voice(path: Path, voice: str, seed: int, family: str, *, repeats: int = 1) -> Path:
    """Render one voice to ``path`` as 24-bit WAV or AIFF, optionally looped."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_voice_bytes(voice, seed, family, repeats, path.suffix == ".aif"))
    return path


def write_library(root: Path, seeds: int = 3) -> Path:
    """One pack per family, in per-class folders under a pack folder."""

    for family in FAMILIES:
        pack = root / f"{family} pack" / "One Shots"
        for seed in range(seeds):
            for voice, folder in VOICE_FOLDERS.items():
                write_voice(pack / folder / f"{voice}_{seed:02d}.wav", voice, seed, family)
    return root


def scanned(tmp_path: Path, seeds: int = 3) -> tuple[Path, Path, ScanResult]:
    """Write a library, configure it and scan it. Returns app-data, root and counts."""

    app_data = tmp_path / "app"
    root = write_library(tmp_path / "library", seeds)
    save_sources([SampleSource(root, "Library")], app_data)
    with reused_measurements():
        return app_data, root, scan_sources(app_data)


def snapshot(root: Path) -> dict[str, Any]:
    """Every file and folder below ``root`` with its bytes, mtime and mode."""

    return {
        path.relative_to(root).as_posix(): (
            path.read_bytes() if path.is_file() else None,
            path.stat().st_mtime_ns,
            path.stat().st_mode,
        )
        for path in sorted(root.rglob("*"))
    }


def family_of(source_path: str) -> str:
    return next(family for family in FAMILIES if source_path.startswith(family))
