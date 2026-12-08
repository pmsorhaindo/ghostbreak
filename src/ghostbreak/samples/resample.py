"""Band-limited resampling to 44.1 kHz with ``scipy.signal.resample_poly``.

SciPy is BSD-3-Clause. ``python-soxr`` / libsoxr (LGPL-2.1-or-later) is not
used. The default ``resample_poly`` window, ``('kaiser', 5.0)``, was measured
and rejected: a 23 kHz tone, which aliases into the top of the 44.1 kHz band,
comes through about 11 dB down. The filter used here is a longer Kaiser
window, still applied by ``resample_poly``.

Design target, for every supported rate:

- passband through 20 kHz
- stopband from 22.05 kHz (the 44.1 kHz Nyquist)
- 96 dB attenuation, which is at the 16-bit noise floor

``kaiserord`` chooses the length and beta. At 48 kHz that is 21,111 taps,
beta 9.620; at 96 kHz it is 42,221 taps, the same beta. Measured figures are
in ``docs/sample-import.md``.

The rational ratio is ``44100:source`` in lowest terms. ``resample_poly``
keeps the first sample aligned with the first input sample, so a one-shot's
attack does not shift by the filter delay.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import firwin, kaiserord, resample_poly

TARGET_RATE = 44100
PASSBAND_HZ = 20_000.0
STOPBAND_HZ = 22_050.0
DESIGN_ATTEN_DB = 96.0
# 48 kHz and 96 kHz land well under this. A rate whose lowest-terms ratio
# needs a longer filter is refused rather than given a weaker transition.
MAX_TAPS = 100_001

_FILTERS: dict[int, tuple[int, int, np.ndarray]] = {}


class UnsupportedRate(ValueError):
    """The rate cannot be converted with the 96 dB Kaiser design."""


def conversion_ratio(src_rate: int, dst_rate: int = TARGET_RATE) -> tuple[int, int]:
    """Return ``(up, down)`` such that ``src_rate * up / down == dst_rate``."""

    if src_rate < 1 or dst_rate < 1:
        raise UnsupportedRate("sample rate must be a positive integer")
    divisor = math.gcd(int(src_rate), int(dst_rate))
    return dst_rate // divisor, src_rate // divisor


def output_frame_count(n_in: int, src_rate: int, dst_rate: int = TARGET_RATE) -> int:
    """Frame count ``resample_poly`` produces for ``n_in`` input frames."""

    if src_rate == dst_rate:
        return n_in
    up, down = conversion_ratio(src_rate, dst_rate)
    scaled = n_in * up
    return scaled // down + (scaled % down != 0)


def polyphase_filter(src_rate: int) -> tuple[int, int, np.ndarray]:
    """Kaiser coefficients for ``resample_poly``, cached per source rate.

    The coefficients are the unity-gain FIR. ``resample_poly`` multiplies
    them by ``up`` itself; callers must not.
    """

    cached = _FILTERS.get(src_rate)
    if cached is not None:
        return cached
    up, down = conversion_ratio(src_rate, TARGET_RATE)
    if up == down:
        raise UnsupportedRate("44.1 kHz does not need a resampler")
    sample_rate = up * src_rate
    nyquist = sample_rate / 2.0
    if not (0 < PASSBAND_HZ < STOPBAND_HZ < nyquist):
        raise UnsupportedRate(
            f"{src_rate} Hz is too low to reach a {int(STOPBAND_HZ)} Hz stopband"
        )
    width = (STOPBAND_HZ - PASSBAND_HZ) / nyquist
    numtaps, beta = kaiserord(DESIGN_ATTEN_DB, width)
    numtaps = int(math.ceil(float(numtaps)))
    if numtaps % 2 == 0:
        numtaps += 1
    if numtaps > MAX_TAPS:
        raise UnsupportedRate(
            f"{src_rate} Hz needs {numtaps} taps for a 96 dB stopband from "
            f"{int(STOPBAND_HZ)} Hz; 48 kHz and 96 kHz are within the limit"
        )
    cutoff = 0.5 * (PASSBAND_HZ + STOPBAND_HZ)
    coeffs = firwin(
        numtaps, cutoff, fs=float(sample_rate), window=("kaiser", float(beta))
    ).astype(np.float64, copy=False)
    designed = (up, down, coeffs)
    _FILTERS[src_rate] = designed
    return designed


def resample_to_44100(samples: np.ndarray, src_rate: int) -> np.ndarray:
    """Resample ``samples`` to 44.1 kHz.

    ``samples`` is float64, shape ``(frames,)`` or ``(frames, channels)``.
    Channels are filtered together and are not mixed. A source that is
    already 44.1 kHz is returned as a float64 copy.
    """

    if src_rate == TARGET_RATE:
        return np.asarray(samples, dtype=np.float64).copy()
    values = np.asarray(samples, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise UnsupportedRate("audio must be mono or a channel matrix")
    up, down, window = polyphase_filter(src_rate)
    converted = resample_poly(
        values, up, down, axis=0, window=window, padtype="constant", cval=0.0
    )
    if squeeze:
        return np.ascontiguousarray(converted[:, 0])
    return np.ascontiguousarray(converted)
