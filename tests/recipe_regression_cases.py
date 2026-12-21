"""Deterministic import cases for the F5-C byte-identical regression.

This module must not import anything from ``ghostbreak.samples.recipe``: the
golden digests in ``sample_recipe_golden.json`` were recorded by running
``run_case`` against the importer as it was before recipes existed (``main`` at
47e8407), and the same code replays them through the recipe path today.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from audio_factory import write_float32_wav, write_pcm_wav
from ghostbreak.samples.pool import import_samples

RATE = 44100

FLAG_SETS: dict[str, dict[str, bool]] = {
    "defaults": {},
    "trim_tail": {"trim_tail": True},
    "fold_mono": {"fold_mono": True},
    "report_leading": {"report_leading_silence": True},
    "trim_leading": {"report_leading_silence": True, "trim_leading": True},
    "short_names": {"short_names": True},
    "tail_and_fold": {"trim_tail": True, "fold_mono": True},
    "everything": {
        "trim_tail": True,
        "fold_mono": True,
        "report_leading_silence": True,
        "trim_leading": True,
        "short_names": True,
    },
}

# Each entry is passed to import_samples next to the flags.
IMPORT_SETTINGS: dict[str, dict[str, Any]] = {
    "wav": {"container": "wav", "dither_seed": 7},
    "wav16": {"container": "wav", "bit_depth": 16, "dither_seed": 7},
    "aiff": {"container": "aiff", "dither_seed": 7},
}


def case_names() -> list[str]:
    return [f"{flags}/{setting}" for flags in FLAG_SETS for setting in IMPORT_SETTINGS]


def _hit(seconds: float, lead_s: float, tau: float, freq: float, seed: int) -> np.ndarray:
    frames = int(round(seconds * RATE))
    t = np.arange(frames) / RATE
    start = int(round(lead_s * RATE))
    body = np.zeros(frames)
    local = t[start:] - t[start]
    body[start:] = 0.6 * np.exp(-local / tau) * np.sin(2 * np.pi * freq * local)
    noise = 1e-5 * np.random.default_rng(seed).standard_normal(frames)
    return body + noise


def build_sources(directory: Path) -> list[Path]:
    """Four synthetic files that reach every importer path."""

    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    mono = _hit(0.5, 0.030, 0.05, 90.0, seed=1)
    kick = directory / "kick_mono_16.wav"
    write_pcm_wav(kick, np.round(mono * 32767.0).astype(np.int16).reshape(-1, 1), RATE)
    paths.append(kick)

    wide_l = _hit(0.4, 0.010, 0.04, 220.0, seed=2)
    wide_r = _hit(0.4, 0.010, 0.04, 330.0, seed=3)
    wide = directory / "snare_wide_24.wav"
    stereo = np.round(np.column_stack((wide_l, wide_r)) * 8388607.0).astype(np.int32)
    write_pcm_wav(wide, stereo, RATE)
    paths.append(wide)

    near_path = directory / "pad_near_mono_48k_float.wav"
    # 48 kHz so the conversion path resamples.
    t = np.arange(int(0.6 * 48000)) / 48000.0
    near48 = 0.5 * np.exp(-t / 0.08) * np.sin(2 * np.pi * 120.0 * t)
    near48 = np.concatenate((np.zeros(960), near48))
    write_float32_wav(near_path, np.column_stack((near48, near48 * 0.999)), 48000)
    paths.append(near_path)

    hat = _hit(0.25, 0.005, 0.02, 7000.0, seed=5)
    hat_path = directory / "hat_float_44k.wav"
    write_float32_wav(hat_path, hat.reshape(-1, 1), RATE)
    paths.append(hat_path)
    return paths


def run_case(case: str, work: Path) -> dict[str, Any]:
    """Import the sources with one flag set and setting; digest everything."""

    flag_name, setting_name = case.split("/")
    sources = build_sources(work / "src")
    pool = work / "set" / "AUDIO"
    result = import_samples(
        sources, pool, **FLAG_SETS[flag_name], **IMPORT_SETTINGS[setting_name]
    )
    files = {}
    records = {}
    for sample in result.samples:
        files[sample.pool_path.name] = hashlib.sha256(
            sample.pool_path.read_bytes()
        ).hexdigest()
        records[sample.pool_path.name] = _jsonable(
            dataclasses.asdict(sample.processing)
        )
    return {"files": files, "records": records}


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def record_all(work: Path) -> dict[str, Any]:
    return {
        case: run_case(case, work / case.replace("/", "_")) for case in case_names()
    }
