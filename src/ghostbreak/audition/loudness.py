"""BS.1770 integrated loudness and A/B level matching (#80).

Uses the public K-weighting helper from #75 plus 400 ms gating blocks with
75% overlap, −70 LKFS absolute gate and −10 LU relative gate (SciPy only).
pyloudnorm is an optional extra and is not required here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ghostbreak.samples.convert import true_peak
from ghostbreak.timbre import apply_k_weighting

LUFS_TARGET = -14.0
TRUE_PEAK_CEILING_DBTP = -1.0
_BLOCK_S = 0.400
_HOP_S = 0.100  # 75% overlap
_ABS_GATE_LKFS = -70.0
_REL_GATE_LU = -10.0
_LOUDNESS_OFFSET = -0.691


@dataclass(frozen=True)
class LevelMatchResult:
    """Level-matched stereo pair and the gains applied."""

    a: np.ndarray
    b: np.ndarray
    lufs_a: float
    lufs_b: float
    gain_a: float
    gain_b: float
    true_peak_a_dbtp: float
    true_peak_b_dbtp: float
    peak_attenuation_db: float


def integrated_loudness(samples: np.ndarray, sample_rate: int) -> float:
    """Return BS.1770 / EBU R128 integrated loudness in LUFS.

    Incomplete trailing blocks are discarded. Raises ``ValueError`` when the
    signal is shorter than one 400 ms block or when no blocks pass the gates.
    """

    audio = _channels(samples)
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, (int, np.integer))
        or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be a positive integer")

    weighted = apply_k_weighting(audio, sample_rate)
    block = int(round(_BLOCK_S * sample_rate))
    hop = int(round(_HOP_S * sample_rate))
    if block < 1 or hop < 1:
        raise ValueError("block/hop round to zero frames")
    if weighted.shape[0] < block:
        raise ValueError("audio shorter than one 400 ms gating block")

    powers: list[float] = []
    start = 0
    while start + block <= weighted.shape[0]:
        chunk = weighted[start : start + block]
        # G_L = G_R = 1.0; sum channel mean-squares (BS.1770).
        mean_square = float(np.mean(np.sum(chunk**2, axis=1)))
        powers.append(mean_square)
        start += hop

    if not powers:
        raise ValueError("no complete gating blocks")

    absolute_ok = [
        p for p in powers if _power_to_lkfs(p) > _ABS_GATE_LKFS
    ]
    if not absolute_ok:
        raise ValueError("no blocks above the absolute gate")

    abs_mean = float(np.mean(absolute_ok))
    relative_threshold = _power_to_lkfs(abs_mean) + _REL_GATE_LU
    relative_ok = [p for p in absolute_ok if _power_to_lkfs(p) > relative_threshold]
    if not relative_ok:
        raise ValueError("no blocks above the relative gate")

    return _power_to_lkfs(float(np.mean(relative_ok)))


def true_peak_dbtp(samples: np.ndarray) -> float:
    """Return 4× oversampled true peak in dBTP."""

    audio = _channels(samples)
    peak = max(float(np.max(np.abs(audio))), true_peak(audio))
    if peak <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(peak)


def level_match(
    a: np.ndarray,
    b: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = LUFS_TARGET,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> LevelMatchResult:
    """Normalise both renders to ``target_lufs``, then equal true-peak guard.

    If either side exceeds ``true_peak_ceiling_dbtp`` after loudness matching,
    both are attenuated by the larger excess so they stay level-matched.
    """

    lufs_a = integrated_loudness(a, sample_rate)
    lufs_b = integrated_loudness(b, sample_rate)
    gain_a = 10.0 ** ((target_lufs - lufs_a) / 20.0)
    gain_b = 10.0 ** ((target_lufs - lufs_b) / 20.0)
    matched_a = np.asarray(a, dtype=np.float64) * gain_a
    matched_b = np.asarray(b, dtype=np.float64) * gain_b

    tp_a = true_peak_dbtp(matched_a)
    tp_b = true_peak_dbtp(matched_b)
    excess_a = max(0.0, tp_a - true_peak_ceiling_dbtp)
    excess_b = max(0.0, tp_b - true_peak_ceiling_dbtp)
    peak_attenuation_db = max(excess_a, excess_b)
    if peak_attenuation_db > 0.0:
        peak_gain = 10.0 ** (-peak_attenuation_db / 20.0)
        matched_a = matched_a * peak_gain
        matched_b = matched_b * peak_gain
        gain_a *= peak_gain
        gain_b *= peak_gain
        tp_a = true_peak_dbtp(matched_a)
        tp_b = true_peak_dbtp(matched_b)

    return LevelMatchResult(
        a=matched_a,
        b=matched_b,
        lufs_a=integrated_loudness(matched_a, sample_rate),
        lufs_b=integrated_loudness(matched_b, sample_rate),
        gain_a=gain_a,
        gain_b=gain_b,
        true_peak_a_dbtp=tp_a,
        true_peak_b_dbtp=tp_b,
        peak_attenuation_db=peak_attenuation_db,
    )


def _power_to_lkfs(mean_square: float) -> float:
    if mean_square <= 0.0:
        return float("-inf")
    return _LOUDNESS_OFFSET + 10.0 * math.log10(mean_square)


def _channels(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        return audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("expected mono or stereo audio")
    return audio
