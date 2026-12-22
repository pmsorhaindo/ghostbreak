"""Render a PatternDocument v1 to a cached WAV with the reference renderer.

``audition.render.render`` stays the reference. This module adapts a
:class:`~ghostbreak.model.pattern_doc.PatternDocument` and a synthetic kit spec
to it, encodes 24-bit stereo WAV bytes and stores them content-addressed as
``<sha256>.wav`` under the studio cache. Callers get the path back; nothing
here logs it.

Kit spec (JSON object, no filesystem paths)::

    {"kind": "synthetic", "family": "bright-clean", "seed": 0,
     "tracks": {"0": "kick", "1": "snare", "2": "closed_hat", "3": "rim"}}

Every key is optional. Tracks without a voice stay silent. Without ``tracks``,
``render_pattern`` voices all eight tracks (:data:`FULL_TRACK_ROLES`);
``synthetic_kit`` alone keeps the four core tracks, which is what
``kit.chain_preview`` builds its chain from.

``kit_dir`` replaces the synthetic voices with the one-shots of a stored kit
(:mod:`ghostbreak.kits.stored`).

``FILL`` trigs are silent and ``!FILL`` trigs sound unless FILL mode is on:
``fill_active`` turns it on throughout, ``fill_last_bar`` for the last bar of
each loop. Other trig conditions depend on playback history or chance, which
this renderer does not model, so those trigs always play.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.audition.render import (
    LOCK_APPROXIMATION_NOTE,
    PREVIEW_ONLY_LOCK_KEYS,
    RENDER_VERSION,
    SAMPLE_RATE,
    SCALES,
    check_render_length,
    render,
)
from ghostbreak.kits.stored import load_stored_kit
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.audio import encode_wav
from ghostbreak.samples.convert import quantize_pcm
from ghostbreak.samples.synth import FAMILIES, VOICES, render_voice

STUDIO_CACHE = Path("data/private/studio-cache")
BIT_DEPTH = 24
DEFAULT_FAMILY = "bright-clean"
DEFAULT_TRACK_ROLES: Mapping[int, str] = {
    0: "kick",
    1: "snare",
    2: "closed_hat",
    3: "rim",
}
AUX_TRACK_ROLES: Mapping[int, str] = {
    4: "clap",
    5: "open_hat",
    6: "shaker",
    7: "ghost_snare",
}
FULL_TRACK_ROLES: Mapping[int, str] = {**DEFAULT_TRACK_ROLES, **AUX_TRACK_ROLES}
KIT_KEYS = ("kind", "family", "seed", "tracks")
MAX_SEED = 2**31 - 1
STEPS_PER_BAR: Mapping[str, int] = {"1X": 16, "1/2X": 8, "1/4X": 4}


@dataclass(frozen=True)
class PatternRender:
    """Metadata for one cached render. ``path`` is private and never logged."""

    path: Path
    sha256: str
    pattern_id: str
    tempo: float
    scale: str
    frames: int
    sample_rate: int
    channels: int
    bit_depth: int
    duration_s: float
    rms: float
    peak: float
    render_version: int
    fill_active: bool = False
    fill_last_bar: bool = False
    kit_id: str | None = None
    preview_only_locks: tuple[str, ...] = ()
    ignored_locks: tuple[str, ...] = ()

    @property
    def preview_only(self) -> bool:
        """True when the render approximated or encountered preview-only step locks."""

        return bool(self.preview_only_locks or self.ignored_locks)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": str(self.path),
            "sha256": self.sha256,
            "pattern_id": self.pattern_id,
            "tempo": self.tempo,
            "scale": self.scale,
            "frames": self.frames,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "duration_s": self.duration_s,
            "rms": self.rms,
            "peak": self.peak,
            "render_version": self.render_version,
            "fill_active": self.fill_active,
            "fill_last_bar": self.fill_last_bar,
            "kit_id": self.kit_id,
        }
        if self.preview_only:
            data["preview_only"] = True
            data["preview_only_locks"] = list(self.preview_only_locks)
            data["ignored_locks"] = list(self.ignored_locks)
            data["preview_only_note"] = LOCK_APPROXIMATION_NOTE
        return data


@dataclass(frozen=True)
class _DocumentBreak:
    """The slice of a Break the reference renderer reads."""

    steps: int
    hits: tuple[Hit, ...]


def synthetic_kit(
    spec: Mapping[str, Any] | None = None,
    *,
    default_roles: Mapping[int, str] = DEFAULT_TRACK_ROLES,
) -> dict[int, np.ndarray]:
    """Build ``{track: float audio}`` from a synthetic kit spec.

    ``default_roles`` is the track → role map used when the spec has no
    ``tracks``. It defaults to the four core tracks.
    """

    if spec is None:
        spec = {}
    if not isinstance(spec, Mapping):
        raise TypeError("kit must be an object or null")
    unknown = set(spec) - set(KIT_KEYS)
    if unknown:
        raise ValueError(f"kit has unknown keys {sorted(unknown)}")
    if spec.get("kind", "synthetic") != "synthetic":
        raise ValueError("only synthetic kits are supported")
    family = spec.get("family", DEFAULT_FAMILY)
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"kit family must be one of {sorted(FAMILIES)}")
    seed = spec.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("kit seed must be an integer")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"kit seed must be 0 to {MAX_SEED}")

    roles = spec.get("tracks")
    if roles is None:
        track_roles = dict(default_roles)
    else:
        if not isinstance(roles, Mapping) or not roles:
            raise ValueError("kit tracks must be a non-empty object")
        track_roles = {}
        for key, role in roles.items():
            track = _track_key(key)
            if not isinstance(role, str) or role not in VOICES:
                raise ValueError(f"kit role must be one of {list(VOICES)}")
            track_roles[track] = role

    cache: dict[str, np.ndarray] = {}
    kit: dict[int, np.ndarray] = {}
    for track in sorted(track_roles):
        role = track_roles[track]
        if role not in cache:
            cache[role] = render_voice(role, seed, family)
        kit[track] = cache[role]
    return kit


def _active_step_locks(
    document: PatternDocument,
    *,
    scale: str,
    fill_active: bool,
    fill_last_bar: bool,
) -> tuple[dict[tuple[int, int], Mapping[str, int]], tuple[str, ...], tuple[str, ...]]:
    """Collect active step locks and split them into preview-only vs ignored keys."""

    fill_from = document.length + 1
    if fill_active:
        fill_from = 1
    elif fill_last_bar:
        bar = STEPS_PER_BAR[scale]
        fill_from = (document.length - 1) // bar * bar + 1

    step_locks: dict[tuple[int, int], Mapping[str, int]] = {}
    modeled: set[str] = set()
    ignored: set[str] = set()
    supported = PREVIEW_ONLY_LOCK_KEYS | {"vol"}
    for track in document.tracks:
        for step in track.steps:
            if not step.plays(fill=step.step >= fill_from):
                continue
            if step.locks:
                step_locks[(track.index, step.step)] = step.locks
                for key in step.locks:
                    if key in supported:
                        modeled.add(key)
                    else:
                        ignored.add(key)
    return step_locks, tuple(sorted(modeled)), tuple(sorted(ignored))


def render_pattern_audio(
    document: PatternDocument,
    kit: Mapping[int, np.ndarray],
    *,
    tempo: float | None = None,
    scale: str = "1X",
    fill_active: bool = False,
    fill_last_bar: bool = False,
) -> np.ndarray:
    """Render ``document`` with the reference renderer to float stereo."""

    if not isinstance(document, PatternDocument):
        raise TypeError("document must be a PatternDocument")
    for name, value in (("fill_active", fill_active), ("fill_last_bar", fill_last_bar)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    fill_from = document.length + 1
    if fill_active:
        fill_from = 1
    elif fill_last_bar:
        # The bar that ends the pattern, which is short when length is not whole bars.
        bar = STEPS_PER_BAR[scale]
        fill_from = (document.length - 1) // bar * bar + 1
    ordered = sorted(
        (step.seq, Hit(track.index, step.step, step.velocity))
        for track in document.tracks
        for step in track.steps
        if step.plays(fill=step.step >= fill_from)
    )
    step_locks, _, _ = _active_step_locks(
        document, scale=scale, fill_active=fill_active, fill_last_bar=fill_last_bar
    )
    break_ = _DocumentBreak(document.length, tuple(hit for _, hit in ordered))
    return render(
        break_,
        kit,
        float(document.bpm_hint if tempo is None else _tempo(tempo)),
        groove=document.offsets(),
        locks=step_locks or None,
        scale=scale,
    )


def encode_render(audio: np.ndarray) -> bytes:
    """Peak-limit to full scale, quantise without dither and encode 24-bit WAV."""

    samples = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1.0:
        samples = samples / peak
    pcm = quantize_pcm(samples, BIT_DEPTH, dither=False, rng=np.random.default_rng(0))
    return encode_wav(pcm, SAMPLE_RATE, BIT_DEPTH)


def render_pattern(
    document: PatternDocument,
    kit: Mapping[str, Any] | None = None,
    *,
    tempo: float | None = None,
    scale: str = "1X",
    cache_dir: str | Path | None = None,
    kit_dir: str | Path | None = None,
    fill_active: bool = False,
    fill_last_bar: bool = False,
) -> PatternRender:
    """Render ``document`` to ``<cache_dir>/<sha256>.wav`` and describe it.

    ``kit`` is a synthetic kit spec (see the module docstring). ``kit_dir`` is
    a stored kit folder whose WAVs are used instead; give one or the other.
    ``fill_active`` and ``fill_last_bar`` turn on FILL mode. ``tempo``
    defaults to the document's ``bpm_hint``. ``cache_dir`` defaults to
    ``data/private/studio-cache``. The same inputs give the same file, so an
    existing file with that name is kept when its content hash matches and
    rewritten otherwise. A render over ``MAX_RENDER_SECONDS`` is refused before
    any voice is decoded.
    """

    if not isinstance(document, PatternDocument):
        raise TypeError("document must be a PatternDocument")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    played = float(document.bpm_hint) if tempo is None else _tempo(tempo)
    check_render_length(document.length, played, scale)
    kit_id = None
    if kit_dir is not None:
        if kit is not None:
            raise ValueError("give either kit or kit_dir, not both")
        stored = load_stored_kit(kit_dir)
        kit_id = stored.kit_id
        voices = stored.voices()
    else:
        voices = synthetic_kit(kit, default_roles=FULL_TRACK_ROLES)
    audio = render_pattern_audio(
        document,
        voices,
        tempo=tempo,
        scale=scale,
        fill_active=fill_active,
        fill_last_bar=fill_last_bar,
    )
    _, preview_only_locks, ignored_locks = _active_step_locks(
        document, scale=scale, fill_active=fill_active, fill_last_bar=fill_last_bar
    )
    data = encode_render(audio)
    digest = hashlib.sha256(data).hexdigest()

    target = store_wav(data, cache_dir)
    decoded = _decode_peak_rms(data)
    return PatternRender(
        path=target,
        sha256=digest,
        pattern_id=document.id,
        tempo=played,
        scale=scale,
        frames=int(audio.shape[0]),
        sample_rate=SAMPLE_RATE,
        channels=int(audio.shape[1]),
        bit_depth=BIT_DEPTH,
        duration_s=audio.shape[0] / SAMPLE_RATE,
        rms=decoded[1],
        peak=decoded[0],
        render_version=RENDER_VERSION,
        fill_active=fill_active,
        fill_last_bar=fill_last_bar,
        kit_id=kit_id,
        preview_only_locks=preview_only_locks,
        ignored_locks=ignored_locks,
    )


def store_wav(data: bytes, cache_dir: str | Path | None = None) -> Path:
    """Write ``data`` to ``<cache_dir>/<sha256>.wav`` and return that path.

    An existing file with that name is kept when its content hash matches and
    rewritten otherwise. ``cache_dir`` defaults to ``data/private/studio-cache``.
    """

    digest = hashlib.sha256(data).hexdigest()
    folder = Path(STUDIO_CACHE if cache_dir is None else cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder.resolve() / f"{digest}.wav"
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        _write_atomic(target, data)
    return target


def wav_peak_rms(data: bytes) -> tuple[float, float]:
    """Peak and RMS of encoded 24-bit WAV bytes as linear full-scale amplitude."""

    return _decode_peak_rms(data)


def wav_rms(data: bytes) -> float:
    """RMS of encoded 24-bit WAV bytes as linear full-scale amplitude."""

    return _decode_peak_rms(data)[1]


def _decode_peak_rms(data: bytes) -> tuple[float, float]:
    payload = data[data.index(b"data") + 8 :]
    raw = np.frombuffer(payload[: len(payload) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
    value = (
        raw[:, 0].astype(np.int32)
        | (raw[:, 1].astype(np.int32) << 8)
        | (raw[:, 2].astype(np.int32) << 16)
    )
    value = np.where(value >= 1 << 23, value - (1 << 24), value) / float(1 << 23)
    if value.size == 0:
        return 0.0, 0.0
    return float(np.max(np.abs(value))), float(np.sqrt(np.mean(value**2)))


def _track_key(key: object) -> int:
    try:
        track = int(key)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        raise ValueError("kit track keys must be integers 0 to 7") from None
    if not 0 <= track <= 7 or str(track) != str(key):
        raise ValueError("kit track keys must be integers 0 to 7")
    return track


def _tempo(tempo: object) -> float:
    if isinstance(tempo, bool) or not isinstance(tempo, (int, float)):
        raise TypeError("tempo must be a number")
    try:
        return float(tempo)
    except OverflowError:
        raise ValueError("tempo is out of range") from None


def _write_atomic(target: Path, data: bytes) -> None:
    handle, name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
