"""Cached slice-chain preview for the studio app (#106, F3-F).

Builds a synthetic kit's hits into one slice-chain WAV with
:func:`ghostbreak.samples.chain.build_chain`, stores it content-addressed as
``<cache_dir>/<wav_sha256>.wav`` (the same studio cache ``pattern.render``
uses) and describes where every slice sits, so a player can audition one slice
of the chain at a time.

This is a preview only. It never writes ``.ot``, ``markers.work``, a kit bank
or any project file, and it never calls ``write_chain``: the only file it
creates is the cached WAV. The slice marker encoding is unverified on hardware
(#110, scenarios A17-A19), so a preview says how the chain WAV is cut, not how
the Octatrack would read it.

Kit spec (JSON object, no filesystem paths) is the one ``pattern.render``
takes, see :mod:`ghostbreak.audition.pattern_render`. Each distinct voice role
of the kit becomes one hit, in track order, with ``hit_id`` equal to the role.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.audition.pattern_render import (
    DEFAULT_TRACK_ROLES,
    STUDIO_CACHE,
    _track_key,
    _write_atomic,
    synthetic_kit,
)
from ghostbreak.samples.chain import Chain, ChainHit, build_chain
from ghostbreak.samples.convert import quantize_pcm
from ghostbreak.samples.resample import TARGET_RATE

PLAYBACK_SCHEMA = "ghostbreak.slice-playback"
PLAYBACK_VERSION = 1
PREVIEW_BITS = (16, 24)
DEFAULT_PREVIEW_BITS = 16
MAX_GUARD_FRAMES = TARGET_RATE * 10
MAX_ZERO_CROSS_WINDOW = TARGET_RATE


@dataclass(frozen=True)
class SlicePlayback:
    """One slice as a player needs it. ``end_frame`` is exclusive."""

    index: int
    hit_id: str
    role: str | None
    start_frame: int
    end_frame: int
    frames: int
    loop_frame: int | None
    start_s: float
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "hit_id": self.hit_id,
            "role": self.role,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frames": self.frames,
            "loop_frame": self.loop_frame,
            "start_s": self.start_s,
            "duration_s": self.duration_s,
        }


@dataclass(frozen=True)
class ChainPreview:
    """A cached chain WAV plus its slice table. ``path`` is private and never logged."""

    path: Path
    chain: Chain
    slices: tuple[SlicePlayback, ...]

    def to_dict(self) -> dict[str, Any]:
        manifest = self.chain.manifest
        return {
            "schema": PLAYBACK_SCHEMA,
            "version": PLAYBACK_VERSION,
            "read_only": True,
            "path": str(self.path),
            "wav_sha256": manifest.wav_sha256,
            "wav_bytes": manifest.wav_bytes,
            "manifest_id": manifest.manifest_id(),
            "sample_rate": manifest.sample_rate,
            "channels": manifest.channels,
            "bit_depth": manifest.bits,
            "total_frames": manifest.total_frames,
            "duration_s": manifest.total_frames / manifest.sample_rate,
            "guard_frames": manifest.guard_frames,
            "slice_count": manifest.slice_count,
            "slices": [entry.to_dict() for entry in self.slices],
            "manifest": manifest.to_json(),
        }


def chain_hits(
    spec: Mapping[str, Any] | None = None, bits: int = DEFAULT_PREVIEW_BITS
) -> list[ChainHit]:
    """Distinct voices of a synthetic kit spec as ``bits``-deep chain hits, in track order."""

    voices = synthetic_kit(spec)
    roles = _track_roles(spec, voices)
    hits: list[ChainHit] = []
    seen: set[str] = set()
    for track in sorted(voices):
        role = roles[track]
        if role in seen:
            continue
        seen.add(role)
        pcm = quantize_pcm(
            voices[track], bits, dither=False, rng=np.random.default_rng(0)
        )
        hits.append(ChainHit(hit_id=role, pcm=pcm, role=role))
    return hits


def render_chain_preview(
    kit: Mapping[str, Any] | None = None,
    *,
    bits: int = DEFAULT_PREVIEW_BITS,
    guard_frames: int = 0,
    zero_cross_window: int = 0,
    cache_dir: str | Path | None = None,
) -> ChainPreview:
    """Build the kit's chain and cache the WAV at ``<cache_dir>/<sha256>.wav``.

    ``kit`` is a synthetic kit spec (see the module docstring). ``bits`` is 16
    or 24 (voices are quantised to it, undithered). ``cache_dir``
    defaults to ``data/private/studio-cache``. An existing file with the
    chain's hash is kept when its bytes match and rewritten otherwise. Nothing
    else is written.
    """

    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in PREVIEW_BITS:
        raise ValueError(f"bits must be one of {PREVIEW_BITS}")
    _bounded(guard_frames, "guard_frames", MAX_GUARD_FRAMES)
    _bounded(zero_cross_window, "zero_cross_window", MAX_ZERO_CROSS_WINDOW)

    chain = build_chain(
        chain_hits(kit, bits),
        sample_rate=TARGET_RATE,
        bits=bits,
        guard_frames=guard_frames,
        zero_cross_window=zero_cross_window,
    )

    folder = Path(STUDIO_CACHE if cache_dir is None else cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder.resolve() / f"{chain.manifest.wav_sha256}.wav"
    if not target.is_file() or target.read_bytes() != chain.wav:
        _write_atomic(target, chain.wav)
    return ChainPreview(path=target, chain=chain, slices=_playback(chain))


def _playback(chain: Chain) -> tuple[SlicePlayback, ...]:
    manifest = chain.manifest
    rate = manifest.sample_rate
    return tuple(
        SlicePlayback(
            index=entry.index,
            hit_id=entry.source.hit_id,
            role=entry.source.role,
            start_frame=entry.start,
            end_frame=entry.end,
            frames=entry.frames,
            loop_frame=entry.loop,
            start_s=entry.start / rate,
            duration_s=entry.frames / rate,
        )
        for entry in manifest.slices
    )


def _track_roles(
    spec: Mapping[str, Any] | None, voices: Mapping[int, np.ndarray]
) -> dict[int, str]:
    tracks = None if spec is None else spec.get("tracks")
    if tracks is None:
        return {track: DEFAULT_TRACK_ROLES[track] for track in voices}
    return {_track_key(key): role for key, role in tracks.items()}


def _bounded(value: object, name: str, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be 0 to {maximum}")


__all__ = [
    "PLAYBACK_SCHEMA",
    "PLAYBACK_VERSION",
    "ChainPreview",
    "SlicePlayback",
    "chain_hits",
    "render_chain_preview",
]
