"""Band-limited resampling to 44.1 kHz with ``scipy.signal.resample_poly``.

SciPy is BSD-3-Clause. ``python-soxr`` / libsoxr (LGPL-2.1-or-later) is not
used. The default ``resample_poly`` window, ``('kaiser', 5.0)``, was measured
and rejected: a 23 kHz tone, which aliases into the top of the 44.1 kHz band,
comes through about 11 dB down. The filter used here is a longer Kaiser
window, still applied by ``resample_poly``.

The stopband starts at ``min(source, 44100) / 2``. Downsampling (48 kHz,
96 kHz, and anything above 44.1 kHz) therefore still cuts from 22.05 kHz,
with the passband through 20 kHz. Upsampling cuts at the source Nyquist,
and the passband is that stopband scaled by ``20000 / 22050``, so images
of the source are rejected instead of a 21 kHz lowpass being applied above
the source Nyquist. Attenuation is 96 dB. 8 kHz, 11.025 kHz, 16 kHz,
22.05 kHz, 24 kHz and 32 kHz all fit that transition. A rate whose
lowest-terms ratio needs more than 100,001 taps is refused (22051 Hz is
one such rate) rather than given a wider transition.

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


def band_edges(src_rate: int) -> tuple[float, float]:
    """Return ``(passband_hz, stopband_hz)`` for ``src_rate``.

    The stopband is the Nyquist of whichever rate is lower, the source or
    44.1 kHz. The passband keeps the same fraction of that stopband as
    20 kHz / 22.05 kHz, so a 48 kHz or 96 kHz source is unchanged and a
    lower source is anti-imaged at its own Nyquist.
    """

    if src_rate < 1:
        raise UnsupportedRate("sample rate must be a positive integer")
    stopband = min(float(src_rate), float(TARGET_RATE)) / 2.0
    passband = stopband * (PASSBAND_HZ / STOPBAND_HZ)
    return passband, stopband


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
    passband, stopband = band_edges(src_rate)
    if not (0 < passband < stopband < nyquist):
        raise UnsupportedRate(
            f"{src_rate} Hz cannot place a stopband at {stopband:.0f} Hz "
            f"under the {nyquist:.0f} Hz intermediate Nyquist"
        )
    width = (stopband - passband) / nyquist
    numtaps, beta = kaiserord(DESIGN_ATTEN_DB, width)
    numtaps = int(math.ceil(float(numtaps)))
    if numtaps % 2 == 0:
        numtaps += 1
    if numtaps > MAX_TAPS:
        raise UnsupportedRate(
            f"{src_rate} Hz needs {numtaps} taps for a 96 dB stopband from "
            f"{stopband:.0f} Hz; the limit is {MAX_TAPS}"
        )
    cutoff = 0.5 * (passband + stopband)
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
