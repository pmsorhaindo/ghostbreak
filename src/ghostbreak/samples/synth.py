"""Seeded numpy drum synth for owned test fixtures and public examples.

Every voice is a pure function of ``(seed, family)``. Random draws use an
isolated ``numpy.random.default_rng`` derived from the kit seed and role, so
call order never changes the arrays. Family presets share one processing
signature across the kit. See ``docs/synth-kit.md``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ghostbreak.samples.audio import encode_wav
from ghostbreak.samples.convert import quantize_pcm, true_peak
from ghostbreak.samples.resample import TARGET_RATE

SAMPLE_RATE = TARGET_RATE
BIT_DEPTH = 24
# Acceptance ceiling for written and in-memory hits.
PEAK_CEILING_DBTP = -0.5
PEAK_CEILING = 10 ** (PEAK_CEILING_DBTP / 20.0)
# Headroom for 24-bit rounding, so decoded WAVs stay under the ceiling too.
PEAK_TARGET = PEAK_CEILING - 1e-5

VOICES = (
    "kick",
    "snare",
    "ghost_snare",
    "closed_hat",
    "open_hat",
    "rim",
    "clap",
    "shaker",
)

_ROLE_IDS = {role: index + 1 for index, role in enumerate(VOICES)}


@dataclass(frozen=True)
class FamilyParams:
    """Shared production signature for one synthetic kit family."""

    bandwidth_hz: float
    noise_floor_db: float
    saturation: float
    room_tail_s: float
    stereo_width: float


FAMILIES: dict[str, FamilyParams] = {
    "dark-lofi": FamilyParams(
        bandwidth_hz=6500.0,
        noise_floor_db=-52.0,
        saturation=1.8,
        room_tail_s=0.045,
        stereo_width=0.25,
    ),
    "bright-clean": FamilyParams(
        bandwidth_hz=18000.0,
        noise_floor_db=-72.0,
        saturation=0.35,
        room_tail_s=0.0,
        stereo_width=0.0,
    ),
}


def family_params(name: str) -> FamilyParams:
    try:
        return FAMILIES[name]
    except KeyError as exc:
        known = ", ".join(sorted(FAMILIES))
        raise ValueError(f"unknown family {name!r}; choose from {known}") from exc


def render_voice(role: str, seed: int, family: str | FamilyParams) -> np.ndarray:
    """Return float64 samples shaped ``(frames, channels)`` for one role."""

    if role not in _ROLE_IDS:
        raise ValueError(f"unknown role {role!r}; choose from {', '.join(VOICES)}")
    _check_seed(seed)
    params = family if isinstance(family, FamilyParams) else family_params(family)
    rng = _voice_rng(seed, role)
    mono = _dry_voice(role, rng)
    processed = _apply_family(mono, params, rng)
    return _limit_peak(processed)


def render_kit(family: str, seed: int) -> dict[str, np.ndarray]:
    """Render every voice for ``family`` at ``seed``."""

    _check_seed(seed)
    params = family_params(family)
    return {role: render_voice(role, seed, params) for role in VOICES}


def write_kit(folder: str | Path, family: str, seed: int) -> Path:
    """Write 44.1 kHz / 24-bit WAVs and a JSON listing for ``family``.

    Uses ``ghostbreak.samples.audio.encode_wav`` after integer quantisation
    with no dither, so the same seed reproduces byte-identical files.
    """

    _check_seed(seed)
    params = family_params(family)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    voices: dict[str, dict[str, object]] = {}
    for role in VOICES:
        samples = render_voice(role, seed, params)
        pcm = quantize_pcm(
            samples, BIT_DEPTH, dither=False, rng=np.random.default_rng(0)
        )
        filename = f"{role}.wav"
        path = out / filename
        path.write_bytes(encode_wav(pcm, SAMPLE_RATE, BIT_DEPTH))
        voices[role] = {
            "file": filename,
            "frames": int(samples.shape[0]),
            "channels": int(samples.shape[1]),
        }
    listing = {
        "family": family,
        "seed": int(seed),
        "sample_rate": SAMPLE_RATE,
        "bit_depth": BIT_DEPTH,
        "peak_ceiling_dbtp": PEAK_CEILING_DBTP,
        "family_params": asdict(params),
        "voices": voices,
    }
    manifest = out / "kit.json"
    manifest.write_text(json.dumps(listing, indent=2, sort_keys=True) + "\n")
    return manifest


def _check_seed(seed: int) -> None:
    if int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")


def _voice_rng(seed: int, role: str) -> np.random.Generator:
    sequence = np.random.SeedSequence([int(seed), _ROLE_IDS[role]])
    return np.random.default_rng(sequence)


def _seconds(seconds: float) -> np.ndarray:
    frames = max(1, int(round(seconds * SAMPLE_RATE)))
    return np.arange(frames, dtype=np.float64) / SAMPLE_RATE


def _exp_decay(t: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-t / max(tau, 1e-6))


def _normalize(signal: np.ndarray, peak: float = 0.9) -> np.ndarray:
    max_abs = float(np.max(np.abs(signal)))
    if max_abs == 0.0:
        return signal
    return signal * (peak / max_abs)


# Every dry voice ends in a raised-cosine fade, so none is cut off mid-decay.
_FADE_OUT_S = {"clap": 0.06, "rim": 0.02}
_DEFAULT_FADE_OUT_S = 0.04


def _dry_voice(role: str, rng: np.random.Generator) -> np.ndarray:
    return _fade_out(_raw_voice(role, rng), _FADE_OUT_S.get(role, _DEFAULT_FADE_OUT_S))


def _raw_voice(role: str, rng: np.random.Generator) -> np.ndarray:
    if role == "kick":
        return _kick(rng)
    if role == "snare":
        return _snare(rng, level=1.0, body_tau=0.055, noise_tau=0.045)
    if role == "ghost_snare":
        return _snare(rng, level=0.32, body_tau=0.028, noise_tau=0.022)
    if role == "closed_hat":
        return _hat(rng, tau=0.028, metallic=True)
    if role == "open_hat":
        return _hat(rng, tau=0.12, metallic=True)
    if role == "rim":
        return _rim(rng)
    if role == "clap":
        return _clap(rng)
    return _shaker(rng)


def _kick(rng: np.random.Generator) -> np.ndarray:
    t = _seconds(0.45)
    start_hz = float(rng.uniform(140.0, 165.0))
    end_hz = float(rng.uniform(45.0, 55.0))
    # Integrate an exponential frequency sweep into phase.
    tau = 0.03
    freq = end_hz + (start_hz - end_hz) * np.exp(-t / tau)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    body = np.sin(phase) * _exp_decay(t, 0.12)
    click_t = _seconds(0.008)
    click = rng.standard_normal(click_t.size) * _exp_decay(click_t, 0.0018)
    click = _highpass(click, 2500.0)
    out = body
    out[: click.size] += 0.12 * click
    return _normalize(out)


def _snare(
    rng: np.random.Generator,
    *,
    level: float,
    body_tau: float,
    noise_tau: float,
) -> np.ndarray:
    duration = max(0.28, 6 * max(body_tau, noise_tau))
    t = _seconds(duration)
    tone_hz = float(rng.uniform(170.0, 195.0))
    body = np.sin(2 * np.pi * tone_hz * t) * _exp_decay(t, body_tau)
    noise = rng.standard_normal(t.size) * _exp_decay(t, noise_tau)
    noise = _bandpass(noise, 800.0, 6500.0)
    return level * _normalize(0.45 * body + 0.9 * noise)


def _hat(rng: np.random.Generator, *, tau: float, metallic: bool) -> np.ndarray:
    duration = max(0.22, 8 * tau)
    t = _seconds(duration)
    if metallic:
        partials = np.zeros_like(t)
        base = float(rng.uniform(2800.0, 3400.0))
        for index in range(6):
            detune = 1.0 + 0.017 * (index - 2.5) + float(rng.uniform(-0.01, 0.01))
            freq = base * (1.0 + 0.55 * index) * detune
            square = np.sign(np.sin(2 * np.pi * freq * t))
            partials += square * (0.55**index)
        noise = rng.standard_normal(t.size)
        signal = 0.3 * partials + 1.0 * noise
    else:
        signal = rng.standard_normal(t.size)
    signal = _highpass(signal, 4500.0) * _exp_decay(t, tau)
    return _normalize(signal)


def _rim(rng: np.random.Generator) -> np.ndarray:
    t = _seconds(0.06)
    tone_hz = float(rng.uniform(780.0, 980.0))
    tone = np.sin(2 * np.pi * tone_hz * t) * _exp_decay(t, 0.01)
    click = rng.standard_normal(t.size) * _exp_decay(t, 0.004)
    click = _bandpass(click, 1200.0, 7000.0)
    return _normalize(0.55 * tone + 0.8 * click)


def _clap(rng: np.random.Generator) -> np.ndarray:
    duration = 0.14
    frames = int(round(duration * SAMPLE_RATE))
    out = np.zeros(frames, dtype=np.float64)
    bursts = int(rng.integers(3, 5))
    for index in range(bursts):
        start = int(round((0.004 + 0.011 * index) * SAMPLE_RATE))
        length = int(round(0.018 * SAMPLE_RATE))
        burst = rng.standard_normal(length) * _exp_decay(
            np.arange(length) / SAMPLE_RATE, 0.006
        )
        burst = _bandpass(burst, 600.0, 5000.0)
        end = min(frames, start + length)
        out[start:end] += burst[: end - start]
    tail_t = np.arange(frames) / SAMPLE_RATE
    tail = rng.standard_normal(frames) * _exp_decay(tail_t, 0.03)
    tail = _bandpass(tail, 500.0, 4500.0)
    # Start the tail inside the bursts so there is no valley to decay through.
    delay = int(round(0.01 * SAMPLE_RATE))
    delayed = np.zeros_like(out)
    delayed[delay:] = tail[:-delay]
    return _normalize(out + 0.7 * delayed)


def _shaker(rng: np.random.Generator) -> np.ndarray:
    t = _seconds(0.22)
    noise = rng.standard_normal(t.size)
    noise = _bandpass(noise, 4000.0, 14000.0)
    # Soft attack, grainy hold, short release.
    attack = np.clip(t / 0.012, 0.0, 1.0)
    hold = np.ones_like(t)
    hold[t > 0.07] = _exp_decay(t[t > 0.07] - 0.07, 0.035)
    return _normalize(noise * attack * hold)


def _apply_family(
    mono: np.ndarray, params: FamilyParams, rng: np.random.Generator
) -> np.ndarray:
    signal = _fade_in(np.asarray(mono, dtype=np.float64))
    if params.saturation > 0:
        # Saturate relative to the voice's own peak, so a ghost snare stays
        # quieter than a snare instead of being driven back to full scale.
        peak = float(np.max(np.abs(signal)))
        if peak > 0:
            drive = 1.0 + params.saturation
            signal = peak * np.tanh(signal / peak * drive) / np.tanh(drive)
    if params.room_tail_s > 0:
        signal = _add_room(signal, params.room_tail_s, rng)
    if params.noise_floor_db > -120:
        floor = 10 ** (params.noise_floor_db / 20.0)
        noise = rng.standard_normal(signal.size) * floor
        # Keep the floor under the decay so envelope gating still finishes.
        gate = _exp_decay(np.arange(signal.size) / SAMPLE_RATE, 0.02)
        signal = signal + noise * gate
    # Pad silence so measure_envelope sees a finished tail.
    pad = int(round(0.08 * SAMPLE_RATE))
    signal = np.pad(signal, (0, pad))
    stereo = _to_channels(signal, params.stereo_width, rng)
    # Last stage, per channel, so noise, room and widening all respect the
    # family's bandwidth ceiling.
    nyquist = SAMPLE_RATE / 2.0
    cutoff = min(params.bandwidth_hz, 0.95 * nyquist)
    return np.column_stack(
        [_ceiling(stereo[:, c], cutoff) for c in range(stereo.shape[1])]
    )


def _fade_out(signal: np.ndarray, seconds: float) -> np.ndarray:
    length = min(signal.size, max(1, int(round(seconds * SAMPLE_RATE))))
    ramp = 0.5 + 0.5 * np.cos(np.pi * np.arange(length) / length)
    out = signal.copy()
    out[-length:] *= ramp
    return out


def _fade_in(signal: np.ndarray, seconds: float = 0.0005) -> np.ndarray:
    """Raised-cosine onset. A non-zero first sample is a step that no
    low-pass can remove, and it would show up as broadband energy."""

    length = min(signal.size, max(1, int(round(seconds * SAMPLE_RATE))))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(length) / length)
    out = signal.copy()
    out[:length] *= ramp
    return out


def _add_room(
    signal: np.ndarray, room_s: float, rng: np.random.Generator
) -> np.ndarray:
    ir_len = max(8, int(round(room_s * SAMPLE_RATE)))
    t = np.arange(ir_len) / SAMPLE_RATE
    ir = rng.standard_normal(ir_len) * _exp_decay(t, room_s / 2.5)
    # Wet energy a quarter of the direct sound. Normalising by peak instead
    # let the summed tail outweigh the hit and cancel its low end at random.
    ir *= 0.25 / max(float(np.sqrt(np.sum(ir**2))), 1e-12)
    ir[0] = 0.0
    wet = np.convolve(signal, ir)[: signal.size + ir_len // 2]
    dry = np.pad(signal, (0, max(0, wet.size - signal.size)))
    return dry + wet[: dry.size]


def _to_channels(
    mono: np.ndarray, width: float, rng: np.random.Generator
) -> np.ndarray:
    """Widen with a short-delayed copy, so each channel decays with the hit.

    ``(L + R) / 2`` stays equal to the mono signal.
    """

    if width <= 0:
        return mono.reshape(-1, 1)
    width = float(np.clip(width, 0.0, 1.0))
    delay = int(rng.integers(17, 41))
    delayed = np.zeros_like(mono)
    delayed[delay:] = mono[:-delay]
    side = 0.5 * width * (delayed - mono)
    return np.column_stack((mono + side, mono - side))


def _limit_peak(samples: np.ndarray) -> np.ndarray:
    peak = max(float(np.max(np.abs(samples))), true_peak(samples))
    if peak <= PEAK_TARGET or peak == 0.0:
        return samples
    return samples * (PEAK_TARGET / peak)


def _ceiling(signal: np.ndarray, cutoff: float) -> np.ndarray:
    """Steep zero-phase low-pass that takes the stopband well below -60 dB."""

    sos = butter(8, float(cutoff), btype="low", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(sos, signal)


def _highpass(signal: np.ndarray, cutoff: float) -> np.ndarray:
    return sosfiltfilt(
        butter(2, float(cutoff), btype="high", fs=SAMPLE_RATE, output="sos"),
        signal,
    )


def _bandpass(signal: np.ndarray, low: float, high: float) -> np.ndarray:
    return sosfiltfilt(
        butter(
            2,
            [float(low), float(high)],
            btype="band",
            fs=SAMPLE_RATE,
            output="sos",
        ),
        signal,
    )
