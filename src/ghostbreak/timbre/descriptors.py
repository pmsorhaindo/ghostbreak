"""One-shot timbre, loudness and stereo descriptors. See docs/timbre-descriptors.md."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, stft

from ghostbreak.envelope import EnvelopeMeasures, measure_envelope
from ghostbreak.pitch import PitchEstimate, estimate_pitch
from ghostbreak.samples.convert import true_peak

_STFT_NPERSEG = 2048
_STFT_HOP = 256
_MIN_DURATION_S = 0.020
_FRAME_ENERGY_DB = -40.0
_CEILING_DB = -60.0
_BANDS_HZ = (
    ("sub", 20.0, 90.0),
    ("body", 90.0, 300.0),
    ("mid", 300.0, 3_000.0),
    ("air", 3_000.0, 16_000.0),
)
_ATTACK_S = 0.015
_BODY_START_S = 0.015
_BODY_END_S = 0.100
_CREST_PEAK_S = 0.030
_CREST_RMS_S = 0.080
_LOUDNESS_WINDOW_S = 0.050
_STEREO_LOWPASS_HZ = 150.0
_LOW_BAND_FLOOR_DB = -60.0
_EPS = 1e-20

# BS.1770-5 Annex 1 analog prototypes (libebur128 / pyloudnorm derivation).
_SHELF_FC = 1_681.974_450_955_533
_SHELF_GAIN_DB = 3.999_843_853_973_347
_SHELF_Q = 0.707_175_236_955_419_6
_SHELF_VB_EXP = 0.499_666_774_154_541_6
_HIGHPASS_FC = 38.135_470_876_024_44
_HIGHPASS_Q = 0.500_327_037_323_877_3
_LOUDNESS_OFFSET_DB = -0.691


@dataclass(frozen=True)
class TimbreDescriptors:
    """Library-layer one-shot descriptors. Units are in each field docstring.

    Missing values are ``None``. Look up ``undefined[field_name]`` for the
    reason. This is Ghostbreak's own set; hit loudness is not LUFS.
    """

    spectral_centroid_hz: float | None = None
    """Energy-weighted mean frequency (Hz) over loud STFT frames."""

    rolloff_85_hz: float | None = None
    """Frequency (Hz) holding 85% of mean-spectrum energy."""

    rolloff_95_hz: float | None = None
    """Frequency (Hz) holding 95% of mean-spectrum energy."""

    bandwidth_ceiling_hz: float | None = None
    """Highest bin (Hz) within 60 dB of the spectral peak."""

    band_sub: float | None = None
    """Fraction of four-band energy in 20–90 Hz."""

    band_body: float | None = None
    """Fraction of four-band energy in 90–300 Hz."""

    band_mid: float | None = None
    """Fraction of four-band energy in 0.3–3 kHz."""

    band_air: float | None = None
    """Fraction of four-band energy in 3–16 kHz."""

    flatness_attack: float | None = None
    """Spectral flatness (0–1) over 0–15 ms."""

    flatness_body: float | None = None
    """Spectral flatness (0–1) over 15–100 ms."""

    rise_time_s: float | None = None
    """Unsmoothed 10%→90% rise of |mono| (seconds)."""

    early_crest_db: float | None = None
    """Peak 0–30 ms over RMS 0–80 ms (dB)."""

    hit_loudness_db: float | None = None
    """Max over 50 ms of K-weighted channel-sum mean-square (dB), no gating."""

    sample_peak_dbfs: float | None = None
    """Sample peak (dBFS)."""

    true_peak_dbtp: float | None = None
    """4× oversampled true peak (dBTP)."""

    lr_correlation: float | None = None
    """Full-band L/R Pearson correlation."""

    lr_correlation_below_150hz: float | None = None
    """L/R correlation after a 150 Hz low-pass."""

    side_mid_ratio_db: float | None = None
    """10·log10(E_side / E_mid) (dB)."""

    mono_fold_loss_db: float | None = None
    """20·log10(rms((L+R)/2) / mean channel RMS) (dB)."""

    undefined: Mapping[str, str] = field(default_factory=dict)
    """Field name → reason when that measure is ``None``. Read-only."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "undefined", MappingProxyType(dict(self.undefined)))


@dataclass(frozen=True)
class OneShotDescriptors:
    """Convenience composition of timbre with existing envelope and pitch."""

    timbre: TimbreDescriptors
    envelope: EnvelopeMeasures
    pitch: PitchEstimate | None


def k_weighting_sos(sample_rate: float | int) -> np.ndarray:
    """Return the two BS.1770 K-weighting biquads as an SOS array.

    Coefficients are derived for ``sample_rate`` by bilinear transform of the
    Annex 1 analog prototypes (shelf then RLB high-pass), matching the
    tabulated 48 kHz coefficients. Public for #80 and other meters.
    """

    fs = float(sample_rate)
    if not math.isfinite(fs) or fs <= 2.0 * _SHELF_FC:
        raise ValueError(f"sample rate must be above {2.0 * _SHELF_FC:.0f} Hz")

    vh = 10.0 ** (_SHELF_GAIN_DB / 20.0)
    vb = vh**_SHELF_VB_EXP
    k = math.tan(math.pi * _SHELF_FC / fs)
    a0 = 1.0 + k / _SHELF_Q + k * k
    shelf = np.array(
        [
            (vh + vb * k / _SHELF_Q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / _SHELF_Q + k * k) / a0,
            1.0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / _SHELF_Q + k * k) / a0,
        ],
        dtype=np.float64,
    )

    k = math.tan(math.pi * _HIGHPASS_FC / fs)
    a0 = 1.0 + k / _HIGHPASS_Q + k * k
    highpass = np.array(
        [
            1.0,
            -2.0,
            1.0,
            1.0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / _HIGHPASS_Q + k * k) / a0,
        ],
        dtype=np.float64,
    )
    return np.vstack((shelf, highpass))


def apply_k_weighting(samples: np.ndarray, sample_rate: float | int) -> np.ndarray:
    """Filter mono or multi-channel audio with the BS.1770 K-weighting cascade.

    ``samples`` is ``(frames,)`` or ``(frames, channels)``. Returns the same
    shape. State starts at rest; there is no gating.
    """

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim not in (1, 2):
        raise ValueError("expected mono or multi-channel audio")
    return sosfilt(k_weighting_sos(sample_rate), audio, axis=0)


def measure_hit_loudness(samples: np.ndarray, sample_rate: float | int) -> float | None:
    """Return ``hit_loudness_db`` alone: the loudest 50 ms K-weighted block.

    Same definition as ``TimbreDescriptors.hit_loudness_db`` (channel-sum
    mean-square, BS.1770 offset, no gating). ``None`` for silence.
    """

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim not in (1, 2) or audio.shape[0] == 0:
        raise ValueError("expected non-empty mono or multi-channel audio")
    if not np.isfinite(audio).all():
        raise ValueError("non-finite sample")
    return _hit_loudness(audio, int(sample_rate))


def measure_timbre(samples: np.ndarray, sample_rate: int) -> TimbreDescriptors:
    """Measure decoded full-scale floats, shape ``(frames,)`` or ``(frames, channels)``.

    No file I/O and no resampling. Mono or stereo only. Undefined measures are
    ``None`` with a reason in ``undefined``. The sample rate must exceed the
    K-weighting floor (about 3.4 kHz), whatever the duration.
    """

    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, (int, np.integer))
        or sample_rate <= 2.0 * _SHELF_FC
    ):
        raise ValueError(
            f"sample rate must be an integer above {2.0 * _SHELF_FC:.0f} Hz"
        )
    rate = int(sample_rate)
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] not in (1, 2):
        raise ValueError("expected mono or stereo audio")
    if not np.isfinite(audio).all():
        raise ValueError("non-finite sample")

    channels = audio
    mono = channels.mean(axis=1)
    undefined: dict[str, str] = {}
    n = len(mono)
    duration = n / rate

    if duration < _MIN_DURATION_S:
        reason = "too_short"
        return TimbreDescriptors(
            undefined={name: reason for name in _all_measure_names()}
        )
    if float(np.max(np.abs(mono))) <= 0.0 and float(np.max(np.abs(channels))) <= 0.0:
        reason = "silent"
        return TimbreDescriptors(
            undefined={name: reason for name in _all_measure_names()}
        )

    centroid = rolloff85 = rolloff95 = ceiling = None
    band_sub = band_body = band_mid = band_air = None
    flat_attack = flat_body = rise = crest = None
    mono_peak = float(np.max(np.abs(mono)))
    if mono_peak <= 0.0:
        for name in (
            "spectral_centroid_hz",
            "rolloff_85_hz",
            "rolloff_95_hz",
            "bandwidth_ceiling_hz",
            "band_sub",
            "band_body",
            "band_mid",
            "band_air",
            "flatness_attack",
            "flatness_body",
            "rise_time_s",
            "early_crest_db",
        ):
            undefined[name] = "silent"
    else:
        spectrum = _mean_loud_spectrum(mono, rate)
        if spectrum is None:
            for name in (
                "spectral_centroid_hz",
                "rolloff_85_hz",
                "rolloff_95_hz",
                "bandwidth_ceiling_hz",
                "band_sub",
                "band_body",
                "band_mid",
                "band_air",
            ):
                undefined[name] = "no_spectrum"
        else:
            freqs, power = spectrum
            centroid = _spectral_centroid(freqs, power)
            rolloff85 = _rolloff(freqs, power, 0.85)
            rolloff95 = _rolloff(freqs, power, 0.95)
            ceiling = _bandwidth_ceiling(freqs, power)
            bands = _band_ratios(freqs, power)
            if bands is None:
                for name in ("band_sub", "band_body", "band_mid", "band_air"):
                    undefined[name] = "no_band_energy"
            else:
                band_sub, band_body, band_mid, band_air = bands

        flat_attack = _spectral_flatness_window(mono, rate, 0.0, _ATTACK_S)
        if flat_attack is None:
            undefined["flatness_attack"] = "empty_window"
        flat_body = _spectral_flatness_window(mono, rate, _BODY_START_S, _BODY_END_S)
        if flat_body is None:
            undefined["flatness_body"] = "empty_window"

        rise = _rise_time(mono, rate)
        if rise is None:
            undefined["rise_time_s"] = "no_rise"

        crest = _early_crest(mono, rate)
        if crest is None:
            undefined["early_crest_db"] = "silent_window"

    loudness = _hit_loudness(channels, rate)
    if loudness is None:
        undefined["hit_loudness_db"] = "silent"

    peak = float(np.max(np.abs(channels)))
    if peak <= 0.0:
        sample_peak = None
        tp = None
        undefined["sample_peak_dbfs"] = "silent"
        undefined["true_peak_dbtp"] = "silent"
    else:
        sample_peak = 20.0 * math.log10(peak)
        tp = 20.0 * math.log10(max(peak, true_peak(channels)))

    corr = corr_low = side_mid = fold = None
    if channels.shape[1] < 2:
        for name in (
            "lr_correlation",
            "lr_correlation_below_150hz",
            "side_mid_ratio_db",
            "mono_fold_loss_db",
        ):
            undefined[name] = "mono"
    else:
        left, right = channels[:, 0], channels[:, 1]
        corr = _correlation(left, right)
        if corr is None:
            undefined["lr_correlation"] = "silent"
        low_left = _lowpass(left, rate, _STEREO_LOWPASS_HZ)
        low_right = _lowpass(right, rate, _STEREO_LOWPASS_HZ)
        low_fraction = _low_band_fraction(left, right, rate)
        if low_fraction is None:
            undefined["lr_correlation_below_150hz"] = "silent"
        elif low_fraction < 10.0 ** (_LOW_BAND_FLOOR_DB / 10.0):
            undefined["lr_correlation_below_150hz"] = "no_low_band_energy"
        else:
            corr_low = _correlation(low_left, low_right)
            if corr_low is None:
                undefined["lr_correlation_below_150hz"] = "silent"
        side_mid = _side_mid_ratio(left, right)
        if side_mid is None:
            undefined["side_mid_ratio_db"] = "no_side_or_mid"
        fold = _mono_fold_loss(left, right)
        if fold is None:
            undefined["mono_fold_loss_db"] = "silent"

    return TimbreDescriptors(
        spectral_centroid_hz=centroid,
        rolloff_85_hz=rolloff85,
        rolloff_95_hz=rolloff95,
        bandwidth_ceiling_hz=ceiling,
        band_sub=band_sub,
        band_body=band_body,
        band_mid=band_mid,
        band_air=band_air,
        flatness_attack=flat_attack,
        flatness_body=flat_body,
        rise_time_s=rise,
        early_crest_db=crest,
        hit_loudness_db=loudness,
        sample_peak_dbfs=sample_peak,
        true_peak_dbtp=tp,
        lr_correlation=corr,
        lr_correlation_below_150hz=corr_low,
        side_mid_ratio_db=side_mid,
        mono_fold_loss_db=fold,
        undefined=dict(undefined),
    )


def describe_oneshot(
    samples: np.ndarray,
    sample_rate: int,
    *,
    instrument: str | None = None,
    pitch_method: str = "spectrum",
    is_loop: bool = False,
) -> OneShotDescriptors:
    """Compose timbre with ``measure_envelope`` and optional ``estimate_pitch``.

    Pass ``instrument`` to include a pitch estimate. Mono or stereo only;
    stereo is downmixed for pitch. Envelope and pitch modules are not modified.
    """

    timbre = measure_timbre(samples, sample_rate)
    envelope = measure_envelope(samples, sample_rate, is_loop=is_loop)
    pitch = None
    if instrument is not None:
        audio = np.asarray(samples, dtype=np.float64)
        if audio.ndim == 2:
            mono = audio.mean(axis=1)
        else:
            mono = audio
        pitch = estimate_pitch(
            mono, sample_rate, instrument=instrument, method=pitch_method
        )
    return OneShotDescriptors(timbre=timbre, envelope=envelope, pitch=pitch)


def _all_measure_names() -> tuple[str, ...]:
    return tuple(
        name
        for name in TimbreDescriptors.__dataclass_fields__
        if name != "undefined"
    )


def _mean_loud_spectrum(
    mono: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray] | None:
    nperseg = min(_STFT_NPERSEG, len(mono))
    if nperseg < 8:
        return None
    hop = min(_STFT_HOP, max(1, nperseg // 4))
    freqs, _, zxx = stft(
        mono,
        fs=rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary=None,
        padded=False,
    )
    power = np.abs(zxx) ** 2
    frame_energy = power.sum(axis=0)
    peak = float(frame_energy.max())
    if peak <= 0.0:
        return None
    loud = frame_energy >= peak * 10.0 ** (_FRAME_ENERGY_DB / 10.0)
    if not np.any(loud):
        return None
    mean_power = power[:, loud].mean(axis=1)
    if float(mean_power.sum()) <= 0.0:
        return None
    return freqs, mean_power


def _spectral_centroid(freqs: np.ndarray, power: np.ndarray) -> float | None:
    total = float(power.sum())
    if total <= 0.0:
        return None
    return float(np.dot(freqs, power) / total)


def _rolloff(freqs: np.ndarray, power: np.ndarray, fraction: float) -> float | None:
    total = float(power.sum())
    if total <= 0.0:
        return None
    cumulative = np.cumsum(power)
    index = int(np.searchsorted(cumulative, fraction * total))
    index = min(index, len(freqs) - 1)
    return float(freqs[index])


def _bandwidth_ceiling(freqs: np.ndarray, power: np.ndarray) -> float | None:
    peak = float(power.max())
    if peak <= 0.0:
        return None
    above = np.flatnonzero(power >= peak * 10.0 ** (_CEILING_DB / 10.0))
    if not above.size:
        return None
    return float(freqs[above[-1]])


def _band_ratios(
    freqs: np.ndarray, power: np.ndarray
) -> tuple[float, float, float, float] | None:
    energies: list[float] = []
    for _, low, high in _BANDS_HZ:
        mask = (freqs >= low) & (freqs < high)
        energies.append(float(power[mask].sum()) if np.any(mask) else 0.0)
    total = sum(energies)
    if total <= 0.0:
        return None
    ratios = tuple(e / total for e in energies)
    assert len(ratios) == 4
    return ratios[0], ratios[1], ratios[2], ratios[3]


def _spectral_flatness_window(
    mono: np.ndarray, rate: int, start_s: float, end_s: float
) -> float | None:
    start = round(start_s * rate)
    stop = round(end_s * rate)
    segment = mono[start:stop]
    if len(segment) < 8 or float(np.max(np.abs(segment))) <= 0.0:
        return None
    nperseg = min(_STFT_NPERSEG, len(segment))
    hop = min(_STFT_HOP, max(1, nperseg // 4))
    _, _, zxx = stft(
        segment,
        fs=rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary=None,
        padded=False,
    )
    # Skip DC. Flatness is a per-frame measure; pooling frames would mix
    # temporal decay into it.
    power = (np.abs(zxx) ** 2)[1:, :]
    frame_energy = power.sum(axis=0)
    peak = float(frame_energy.max())
    if peak <= 0.0:
        return None
    loud = np.flatnonzero(frame_energy >= peak * 10.0 ** (_FRAME_ENERGY_DB / 10.0))
    values = []
    for index in loud:
        frame = power[:, index]
        frame = np.maximum(frame, _EPS * float(frame.max()))
        values.append(math.exp(float(np.mean(np.log(frame)))) / float(np.mean(frame)))
    return float(np.mean(values))


def _rise_time(mono: np.ndarray, rate: int) -> float | None:
    level = np.abs(mono)
    peak = float(level.max())
    if peak <= 0.0:
        return None
    # First time the running max reaches 10% and 90% of the global peak.
    running = np.maximum.accumulate(level)
    ten = np.flatnonzero(running >= 0.10 * peak)
    ninety = np.flatnonzero(running >= 0.90 * peak)
    if not ten.size or not ninety.size:
        return None
    start = int(ten[0])
    end = int(ninety[0])
    if end <= start:
        return None
    return (end - start) / rate


def _early_crest(mono: np.ndarray, rate: int) -> float | None:
    peak_n = min(len(mono), round(_CREST_PEAK_S * rate))
    rms_n = min(len(mono), round(_CREST_RMS_S * rate))
    if peak_n == 0 or rms_n == 0:
        return None
    peak = float(np.max(np.abs(mono[:peak_n])))
    rms = float(np.sqrt(np.mean(mono[:rms_n] ** 2)))
    if peak <= 0.0 or rms <= 0.0:
        return None
    return 20.0 * math.log10(peak / rms)


def _hit_loudness(channels: np.ndarray, rate: int) -> float | None:
    weighted = apply_k_weighting(channels, rate)
    if weighted.ndim == 1:
        weighted = weighted[:, None]
    window = max(1, round(_LOUDNESS_WINDOW_S * rate))
    if len(weighted) < window:
        # Short hits: one block over the whole file. No zero-padding.
        z = np.mean(weighted**2, axis=0)
        total = float(np.sum(z))
        if total <= 0.0:
            return None
        return _LOUDNESS_OFFSET_DB + 10.0 * math.log10(total)

    # Sum channels first (G_L = G_R = 1), then take an O(N) sliding mean.
    total_power = np.sum(weighted**2, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(total_power)))
    peak = float(np.max(cumulative[window:] - cumulative[:-window])) / window
    if peak <= 0.0:
        return None
    return _LOUDNESS_OFFSET_DB + 10.0 * math.log10(peak)


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if float(np.std(left)) <= 0.0 or float(np.std(right)) <= 0.0:
        if float(np.max(np.abs(left))) <= 0.0 and float(np.max(np.abs(right))) <= 0.0:
            return None
        # Constant non-zero channels: treat identical constants as 1.
        if np.allclose(left, right):
            return 1.0
        if np.allclose(left, -right):
            return -1.0
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _low_band_fraction(left: np.ndarray, right: np.ndarray, rate: int) -> float | None:
    """Share of Hann-windowed spectral energy at or below the stereo split.

    The window keeps edge transients from leaking into the low band, which
    the causal-edge handling of the low-pass itself cannot guarantee.
    """

    window = np.hanning(len(left))
    freqs = np.fft.rfftfreq(len(left), 1.0 / rate)
    power = np.abs(np.fft.rfft(left * window)) ** 2 + np.abs(np.fft.rfft(right * window)) ** 2
    total = float(power.sum())
    if total <= 0.0:
        return None
    return float(power[freqs <= _STEREO_LOWPASS_HZ].sum()) / total


def _lowpass(signal: np.ndarray, rate: int, cutoff_hz: float) -> np.ndarray:
    nyquist = 0.5 * rate
    if cutoff_hz >= nyquist:
        return signal
    sos = butter(4, cutoff_hz / nyquist, btype="low", output="sos")
    # filtfilt needs enough samples; fall back to causal for very short audio.
    if len(signal) < 24:
        return sosfilt(sos, signal)
    return sosfiltfilt(sos, signal)


def _side_mid_ratio(left: np.ndarray, right: np.ndarray) -> float | None:
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    e_mid = float(np.mean(mid**2))
    e_side = float(np.mean(side**2))
    if e_mid <= _EPS:
        return None
    if e_side <= _EPS:
        return None
    return 10.0 * math.log10(e_side / e_mid)


def _mono_fold_loss(left: np.ndarray, right: np.ndarray) -> float | None:
    mid = 0.5 * (left + right)
    rms_mid = float(np.sqrt(np.mean(mid**2)))
    rms_l = float(np.sqrt(np.mean(left**2)))
    rms_r = float(np.sqrt(np.mean(right**2)))
    mean_channel = 0.5 * (rms_l + rms_r)
    if mean_channel <= 0.0:
        return None
    if rms_mid <= 0.0:
        return -math.inf
    return 20.0 * math.log10(rms_mid / mean_channel)
