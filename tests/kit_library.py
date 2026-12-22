"""A synthetic sample library on disk for the kit store, learning and RPC tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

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


def write_voice(path: Path, voice: str, seed: int, family: str, *, repeats: int = 1) -> Path:
    """Render one voice to ``path`` as 24-bit WAV or AIFF, optionally looped."""

    samples = np.tile(render_voice(voice, seed, family), (repeats, 1))
    pcm = quantize_pcm(samples, 24, dither=False, rng=np.random.default_rng(0))
    path.parent.mkdir(parents=True, exist_ok=True)
    encode = encode_aiff if path.suffix == ".aif" else encode_wav
    path.write_bytes(encode(pcm, 44100, 24))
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
