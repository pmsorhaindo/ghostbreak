"""Micro-timing and dynamics of a drum loop. See docs/groove-mining.md.

The loop is assumed to start on a downbeat, hold one tempo and be in 4/4 on a
sixteenth grid. One tick is 1/24 of a sixteenth, as on the Octatrack. Results
hold numbers only: no audio, file name or path.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from ghostbreak.generator.groove import BAR_STEPS, DRIFT_BARS
from ghostbreak.onset.detectors import _HOP, _WINDOW, _superflux
from ghostbreak.samples.resample import TARGET_RATE, resample_to_44100

ROLES = ("kick", "snare", "hat", "perc")
TICKS_PER_STEP = 24
MAX_TICKS = 23
MAX_ANALYSIS_S = 64.0
DENSE_STEP_S = 0.065
GHOST_DB = -9.0
"""A hit this far below its role's loud hits is a ghost note."""

_MIN_EVENTS = 4
_MIN_GAP_S = 0.030
_CHUNK = 4096
_FLUX_RATIO = 0.07
_EVENT_FLOOR = 1e-4  # -40 dB below the loudest hit in every band.
_THRESHOLD = 0.2
_LOOKBACK_S = {"kick": 0.020, "snare": 0.020, "hat": 0.012, "perc": 0.012}
"""A hat 15 ms after a kick can own the onset frame, so look back past it. For
the top roles that would reach the tail of the hit before."""
_TAIL_SHARE = 0.4
"""With the level before a hit above this share of its peak, the tail is in the way."""
_BANDS = {
    "low": (30.0, 140.0),
    "mid": (200.0, 3_000.0),
    "body": (120.0, 320.0),
    "high": (6_000.0, 18_000.0),
}
# Timing bands keep a hat a few ms early from moving the kick under it.
_TIMING_BANDS = {
    "kick": (30.0, 1_500.0),
    "snare": (200.0, 3_000.0),
    "hat": (6_000.0, 18_000.0),
    "perc": (300.0, 18_000.0),
}


class LoopAnalysisError(ValueError):
    """The audio does not support a groove measurement. Messages name no file."""


@dataclass(frozen=True)
class LoopEvent:
    """One detected hit. ``step`` is one-based from the start of the loop."""

    role: str
    step: int
    time_s: float
    offset_ticks: float
    level_db: float
    """dB relative to the role's loud hits (their 90th percentile)."""

    @property
    def position(self) -> int:
        """Zero-based sixteenth within the bar."""

        return (self.step - 1) % BAR_STEPS

    @property
    def bar(self) -> int:
        return (self.step - 1) // BAR_STEPS

    @property
    def ghost(self) -> bool:
        return self.level_db <= GHOST_DB


@dataclass(frozen=True)
class OffsetStats:
    """Distribution of one role's offsets from the grid. Positive is late."""

    count: int
    mean_ticks: float
    median_ticks: float
    sd_ticks: float
    p10_ticks: float
    p90_ticks: float
    mean_ms: float
    median_ms: float
    sd_ms: float
    p10_ms: float
    p90_ms: float
    histogram: tuple[int, ...]
    """Events per tick from -23 to +23."""


@dataclass(frozen=True)
class LoopAnalysis:
    """Groove measurements of one loop, relative to its own pulse."""

    bpm: float
    bars: int
    lag_ms: float
    """Constant lag removed: median signed residual on the odd sixteenths."""

    anchor: str
    """What tick zero means: ``kick``, ``beat`` or ``median``."""

    fit: float
    """Agreement with the grid after swing, 0 to 1. Random timing gives about 0."""

    events: tuple[LoopEvent, ...]
    roles: Mapping[str, OffsetStats]
    swing_ticks: float | None
    swing_density: float
    """Share of even sixteenths holding a hit (Frane 2017). Counts the steps
    analysed, so a loop that ends inside a bar is not read as sparse."""

    ghost_drag: float | None
    bar_drift: tuple[float, float, float, float] | None
    spread: Mapping[str, float]
    level_spread: Mapping[str, float]
    coupling: Mapping[str, float]
    persistence: float | None
    push_pull: Mapping[str, float] = field(default_factory=dict)
    """Median offset by role on the odd sixteenths, where swing plays no part."""

    @property
    def tick_ms(self) -> float:
        return tick_ms(self.bpm)

    @property
    def dense(self) -> bool:
        """True above about 230 BPM, where quiet hits get lost in the tail before them.

        Treat ghost counts and swing density as lower bounds, and ghost levels
        as rough. See the accuracy table in docs/groove-mining.md.
        """

        return 15 / self.bpm < DENSE_STEP_S

    @property
    def swing_ratio(self) -> float | None:
        """First sixteenth of a pair over the second. 1 is straight, 2 is a triplet."""

        return None if self.swing_ticks is None else swing_ratio(self.swing_ticks)

    @property
    def swing_percent(self) -> float | None:
        """MPC-style swing. 50 is straight."""

        if self.swing_ticks is None:
            return None
        return 100 * (TICKS_PER_STEP + self.swing_ticks) / (2 * TICKS_PER_STEP)

    def curve(self, role: str, kind: str = "offset") -> tuple[float | None, ...]:
        """Median by sixteenth of the bar: ``offset`` in ticks or ``level`` in dB.

        Snare ghost drag is taken out of offsets, and ghosts are left out of
        snare levels. ``GrooveFeel`` stores both separately.
        """

        if kind not in ("offset", "level"):
            raise ValueError("kind must be offset or level")
        cells: list[list[float]] = [[] for _ in range(BAR_STEPS)]
        for event in self.events:
            if event.role != role:
                continue
            ghost = role == "snare" and event.ghost
            if kind == "level":
                if not ghost:
                    cells[event.position].append(event.level_db)
            else:
                drag = (self.ghost_drag or 0.0) if ghost else 0.0
                cells[event.position].append(event.offset_ticks - drag)
        return tuple(float(np.median(cell)) if cell else None for cell in cells)


def tick_ms(bpm: float) -> float:
    """Milliseconds per tick, 1/384 of a whole note."""

    return 60_000 / (bpm * 96)


def swing_ratio(ticks: float) -> float:
    return (TICKS_PER_STEP + ticks) / (TICKS_PER_STEP - ticks)


def swing_ticks(ratio: float) -> float:
    """Ticks that delay the even sixteenths to this swing ratio."""

    return TICKS_PER_STEP * (ratio - 1) / (ratio + 1)


def analyze_loop(
    samples: np.ndarray,
    sample_rate: int,
    *,
    bpm: float | None = None,
    bpm_range: tuple[float, float] = (80.0, 180.0),
    downbeat_s: float = 0.0,
    allowed_roles: Iterable[str] = ROLES,
    role_by_step: Mapping[int, str] | None = None,
) -> LoopAnalysis:
    """Analyse a drum loop held as floats, shape (frames,) or (frames, channels).

    Give ``bpm`` when it is known: a loop alone cannot settle 85 against 170.
    ``downbeat_s`` is where bar 1 starts. ``role_by_step`` overrides the
    label on a sixteenth of the bar (1-16).
    """

    allowed = tuple(allowed_roles)
    if not allowed or any(role not in ROLES for role in allowed):
        raise ValueError(f"roles must come from {ROLES}")
    overrides = dict(role_by_step or {})
    if any(not 1 <= s <= BAR_STEPS or r not in ROLES for s, r in overrides.items()):
        raise ValueError("role_by_step maps steps 1-16 to a role")
    if bpm is not None and not (math.isfinite(bpm) and 30 <= bpm <= 300):
        raise ValueError("bpm must be between 30 and 300")
    if not 30 <= bpm_range[0] < bpm_range[1] <= 300:
        raise ValueError("bpm_range must be increasing and within 30 to 300")
    if not math.isfinite(downbeat_s) or downbeat_s < 0:
        raise ValueError("downbeat_s must be zero or later")

    mono = prepare(samples, sample_rate).mean(axis=1)
    duration = mono.size / TARGET_RATE
    peak = float(np.abs(mono).max())
    if peak == 0:
        raise LoopAnalysisError("silent audio")
    mono = mono / peak

    raw = _describe_events(mono, detect_onsets(mono), allowed)
    raw = [hit for hit in raw if hit.time_s > downbeat_s - _MIN_GAP_S]
    if len(raw) < _MIN_EVENTS:
        raise LoopAnalysisError("too few onsets")
    times = np.array([hit.time_s for hit in raw]) - downbeat_s
    period = _fit_tempo(times, duration - downbeat_s, bpm, bpm_range)
    # Refining must not leave the range the caller asked for.
    limits = None if bpm is not None else (15 / bpm_range[1], 15 / bpm_range[0])
    period, lag, steps = _fit_grid(times, period, limits)
    tempo = bpm if limits is None else float(np.clip(15 / period, *bpm_range))

    ticks = (times - lag - steps * period) / period * TICKS_PER_STEP
    roles = [
        overrides.get(int(step) % BAR_STEPS + 1, hit.role)
        for step, hit in zip(steps, raw, strict=True)
    ]
    roles_array = np.array(roles)
    # The grid can only express one step either way.
    keep = (np.abs(ticks) <= TICKS_PER_STEP / 2) & (steps >= 0)
    if keep.sum() < _MIN_EVENTS:
        raise LoopAnalysisError("too few onsets")

    levels = np.array([hit.level_db for hit in raw])
    for role in set(roles):
        mask = roles_array == role
        levels[mask] -= np.percentile(levels[mask], 90)

    anchor, zero = _anchor(ticks[keep], steps[keep], roles_array[keep])
    ticks = ticks - zero
    events = tuple(
        LoopEvent(roles[i], int(steps[i]) + 1, raw[i].time_s, float(ticks[i]), float(levels[i]))
        for i in np.flatnonzero(keep)
    )
    return _summarise(
        events, bpm=tempo, lag_ms=1000 * lag, anchor=anchor,
        bars=max(1, round((duration - downbeat_s) / (BAR_STEPS * period))),
        # A step counts as observable when at least half of it was analysed.
        observable=round((duration - downbeat_s - lag) / period),
    )


def prepare(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validate, cap the length and return 44.1 kHz floats, shape (frames, channels)."""

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise LoopAnalysisError("expected mono or stereo audio")
    if not np.isfinite(audio).all():
        raise LoopAnalysisError("non-finite sample")
    if sample_rate < 1 or audio.shape[0] < 0.5 * sample_rate:
        raise LoopAnalysisError("shorter than half a second")
    return resample_to_44100(audio[: int(MAX_ANALYSIS_S * sample_rate)], int(sample_rate))


def detect_onsets(mono: np.ndarray) -> np.ndarray:
    """Return onset times in seconds, ghosts included, from 44.1 kHz audio.

    ``onset.detect`` keeps peaks above 25% of the loudest, which drops ghost
    notes. This uses the same SuperFlux curve against its local median, with a
    low floor.
    """

    padded = np.pad(mono, (_WINDOW, _WINDOW + _HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, _WINDOW)[::_HOP]
    hann = np.hanning(_WINDOW)
    parts = []
    for start in range(0, len(frames), _CHUNK):
        # SuperFlux looks two frames back.
        lead = min(2, start)
        magnitude = np.abs(np.fft.rfft(frames[start - lead : start + _CHUNK] * hann))
        parts.append(_superflux(magnitude)[lead:])
    # Five frames is 7 ms: enough to merge the ripple inside one soft attack.
    score = uniform_filter1d(np.concatenate(parts), 5)
    local = median_filter(score, size=2 * round(0.05 * TARGET_RATE / _HOP) + 1)
    loud = np.percentile(score[find_peaks(score)[0]], 98) if score.any() else 0.0
    if loud <= 0:
        return np.empty(0)
    peaks, _ = find_peaks(
        score, height=1.6 * local + _FLUX_RATIO * loud,
        distance=round(_MIN_GAP_S * TARGET_RATE / _HOP),
    )
    return np.maximum(0.0, (peaks * _HOP - _WINDOW / 2) / TARGET_RATE)


@dataclass(frozen=True)
class _RawHit:
    time_s: float
    role: str
    level_db: float


def _band(mono: np.ndarray, low: float, high: float) -> np.ndarray:
    sos = butter(2, (low, high), btype="band", fs=TARGET_RATE, output="sos")
    return sosfiltfilt(sos, mono)


def _describe_events(
    mono: np.ndarray, onsets: np.ndarray, allowed: tuple[str, ...]
) -> list[_RawHit]:
    if not onsets.size:
        return []
    size = mono.size
    positions = np.rint(onsets * TARGET_RATE).astype(int)

    def mean_power(cumulative: np.ndarray, start_s: float, stop_s: float) -> np.ndarray:
        a = np.clip(positions + round(start_s * TARGET_RATE), 0, size)
        b = np.clip(positions + round(stop_s * TARGET_RATE), 0, size)
        return (cumulative[b] - cumulative[a]) / np.maximum(b - a, 1)

    # Ring-on is judged only where the next hit has not started yet.
    gap = np.append(np.diff(onsets), np.inf)
    rise, over_tail, level, sustain, thump = {}, {}, {}, None, None
    for name, edges in _BANDS.items():
        cumulative = np.concatenate(([0.0], np.cumsum(_band(mono, *edges) ** 2)))
        after = mean_power(cumulative, -0.001, 0.025)
        before = mean_power(cumulative, -0.025, -0.004)
        level[name] = after
        rise[name] = np.maximum(0.0, after - before)
        decay = 1.0
        if name in ("mid", "high"):
            # The two halves of that window sit 10.5 ms apart, and the hit is
            # centred 21.25 ms after the later one. The low bands have too few
            # cycles in 10 ms to give a slope.
            early = mean_power(cumulative, -0.025, -0.0145)
            before = mean_power(cumulative, -0.0145, -0.004)
            decay = np.minimum(1.0, before / np.maximum(early, 1e-20)) ** (0.02125 / 0.0105)
        over_tail[name] = np.maximum(0.0, after - before * decay)
        if name == "low":
            # A kick at least doubles the low band. Its rumbling tail does not.
            thump = after > 2 * before
        if name == "high":
            sustain = mean_power(cumulative, 0.045, 0.070) / np.maximum(after, 1e-20)
            sustain[gap < 0.075] = 0.0
    assert sustain is not None and thump is not None

    envelopes = {}
    for role, edges in _TIMING_BANDS.items():
        # One-millisecond power, square-rooted. Centred, so it adds no delay.
        power = uniform_filter1d(_band(mono, *edges) ** 2, round(0.001 * TARGET_RATE))
        envelopes[role] = np.sqrt(np.maximum(power, 0.0))

    loudest = {name: max(float(values.max()), 1e-20) for name, values in rise.items()}

    def rises(powers: Mapping[str, np.ndarray], i: int) -> bool:
        bands = [float(powers[name][i]) for name in ("low", "mid", "high")]
        floors = [_EVENT_FLOOR * loudest[name] for name in ("low", "mid", "high")]
        return (
            any(band >= floor for band, floor in zip(bands, floors))
            and sum(bands) >= _EVENT_FLOOR * max(loudest.values())
        )

    hits = []
    for i, position in enumerate(positions):
        # At 300 BPM a step is 50 ms and a ghost can be quieter than the tail
        # before it. Judge such a hit against the tail's decay, not its level.
        power = rise if rises(rise, i) else over_tail
        if not rises(power, i):
            continue
        low, mid, body, high = (float(power[n][i]) for n in ("low", "mid", "body", "high"))
        total = low + mid + high
        # Compare the drum bands with each other first: a loud hat on the same
        # step can hold most of the energy of a kick or a snare.
        # Whole levels count too: a hat's tail can hide the rise of the next hat.
        whole = {name: float(level[name][i]) for name in ("low", "mid", "high")}
        if (
            "kick" in allowed and thump[i]
            and low > mid and low > 0.05 * total and low > 0.01 * loudest["low"]
        ):
            role = "kick"
        elif (
            "snare" in allowed
            and mid > 0.03 * total and body > 0.15 * mid and whole["high"] > 0.004 * mid
        ):
            role = "snare"  # Shell tone and wire noise. Rims and claps lack the shell.
        elif mid > 0.5 * total and whole["mid"] > whole["high"]:
            role = "perc"
        elif "kick" not in allowed and low > 0.5 * total and whole["low"] > whole["high"]:
            role = "perc"  # A low drum in a loop said to have no kick.
        elif sustain[i] > 0.5 or _rise_s(envelopes["hat"], position) > 0.0055:
            role = "perc"  # Rides ring on; shakers swell in.
        else:
            role = "hat"
        if role not in allowed:
            role = "perc" if "perc" in allowed else "hat" if "hat" in allowed else ""
        if not role:
            continue
        time_s, peak = _attack(envelopes[role], position, _LOOKBACK_S[role])
        hits.append(_RawHit(time_s, role, peak))
    return hits


def _attack(envelope: np.ndarray, position: int, lookback_s: float) -> tuple[float, float]:
    """Return the attack time and peak level in dB around one onset frame.

    The time is the first crossing of 20% of the rise above the preceding
    level. Searching forwards keeps a kick's own cycles from hiding its start.
    """

    window, top, base, start = _attack_window(envelope, position, lookback_s)
    level = 20 * math.log10(max(top, 1e-9))
    threshold = base + _THRESHOLD * (top - base)
    crossed = np.flatnonzero(window >= threshold)
    if top <= base or not crossed.size:
        return position / TARGET_RATE, level
    first = int(crossed[0])
    if first == 0 and start > 0:
        return position / TARGET_RATE, level  # The last hit is still ringing.
    if first == 0:
        return start / TARGET_RATE, level
    before, after = window[first - 1], window[first]
    return (start + first - 1 + (threshold - before) / (after - before)) / TARGET_RATE, level


def _attack_window(
    envelope: np.ndarray, position: int, lookback_s: float
) -> tuple[np.ndarray, float, float, int]:
    """Return the samples to search, their peak, the level before and the start index."""

    ms = TARGET_RATE / 1000
    start = max(0, position - round(lookback_s * TARGET_RATE))
    stop = position + round(22 * ms)
    before = envelope[max(0, start - round(6 * ms)) : start + round(2 * ms)]
    base = float(np.median(before)) if before.size else 0.0
    hit = envelope[position : stop]
    if hit.size and start > 0 and base > _TAIL_SHARE * float(hit.max()):
        # The hit before is still loud here. Start from the dip between the two.
        width = round(2 * ms)
        dip = uniform_filter1d(envelope[start : position + round(3 * ms)], width)
        lowest = int(np.argmin(dip))
        if dip[lowest] < base:
            start, base = start + lowest, float(dip[lowest])
    window = envelope[start:stop]
    return window, float(window.max()), base, start


def _rise_s(envelope: np.ndarray, position: int) -> float:
    """20% to 80% rise time of the smoothed envelope. 0 when a tail covers the start."""

    smooth = uniform_filter1d(
        envelope[max(0, position - 1_500) : position + 1_500], round(0.002 * TARGET_RATE)
    )
    middle = min(position, 1_500)
    window, top, base, start = _attack_window(smooth, middle, _LOOKBACK_S["hat"])
    if top <= base or start > max(0, middle - round(_LOOKBACK_S["hat"] * TARGET_RATE)):
        return 0.0
    low = np.argmax(window >= base + 0.2 * (top - base))
    high = np.argmax(window >= base + 0.8 * (top - base))
    return float(max(0, high - low)) / TARGET_RATE


def _fit_tempo(
    times: np.ndarray, duration: float, bpm: float | None, bpm_range: tuple[float, float]
) -> float:
    """Return the sixteenth period in seconds."""

    if bpm is not None:
        return 15 / bpm
    low, high = (value / 15 for value in bpm_range)
    span = max(float(times[-1]), 1.0)
    rates = np.arange(low, high, 0.02 / span)
    beats = np.outer(rates, times)
    # Score against a swung pair of sixteenths. A straight grid alone reads a
    # hard-swung loop as a faster triplet tempo. Phase is fixed: the loop
    # starts on the grid.
    on_beat = _closeness(beats, 0.0)
    score = np.full(rates.size, -np.inf)
    for swing in range(0, 9, 2):
        pair = np.maximum(on_beat, _closeness(beats, 1 + swing / TICKS_PER_STEP))
        score = np.maximum(score, pair.mean(axis=1) - 0.01 * swing)
    # Slower levels break the tie between a tempo and its multiples.
    for divisor, weight in ((2, 0.2), (4, 0.1)):
        score += weight * np.cos(2 * np.pi * beats / divisor).mean(axis=1)
    # Most loop files hold a whole number of bars.
    bars = duration * rates / BAR_STEPS
    whole = np.abs(bars - np.rint(bars)) * BAR_STEPS / rates < 0.012
    score += 0.25 * (whole & (np.rint(bars) >= 1))
    # With nothing on the even sixteenths, half the tempo explains as much.
    swung = np.abs(beats % 2 - 1) < 0.5
    score -= 0.35 * (swung.mean(axis=1) < 0.05)
    score -= 0.15 * np.log(rates * 15 / 125) ** 2
    return float(1 / rates[int(np.argmax(score))])


def _closeness(steps: np.ndarray, target: float) -> np.ndarray:
    """Cosine of the distance to ``target`` modulo a pair of steps, floored at half a step."""

    distance = np.abs((steps - target + 1) % 2 - 1)
    return np.cos(2 * np.pi * np.minimum(distance, 0.5))


def _fit_grid(
    times: np.ndarray, period: float, limits: tuple[float, float] | None
) -> tuple[float, float, np.ndarray]:
    """Return the refined period, the constant lag and zero-based step numbers.

    ``limits`` bounds the period. ``None`` means the tempo is known and fixed.
    """

    lag = 0.0
    steps = np.rint(times / period)
    for _ in range(4):
        steps = np.rint((times - lag) / period)
        even = steps % 2  # Zero-based odd steps are the swung ones.
        if limits is not None and np.ptp(steps) >= BAR_STEPS / 2:
            columns = [np.ones_like(steps), steps]
            if 0 < even.sum() < even.size:
                columns.append(even)
            residual = times - lag - steps * period
            close = np.abs(residual) <= 0.35 * period
            matrix = np.column_stack(columns)
            if close.sum() >= 2 * len(columns):
                solution, *_ = np.linalg.lstsq(matrix[close], times[close], rcond=None)
                # A fit may correct the tempo, not replace it.
                period = float(np.clip(solution[1], 0.98 * period, 1.02 * period))
                period = min(limits[1], max(limits[0], period))
        # Swing delays only the other half, so it cannot leak into the lag.
        straight = even == 0
        chosen = straight if straight.sum() >= 2 else np.ones_like(straight)
        lag = float(np.median((times - steps * period)[chosen]))
    return period, lag, steps.astype(int)


def _anchor(ticks: np.ndarray, steps: np.ndarray, roles: np.ndarray) -> tuple[str, float]:
    """Pick what counts as zero, so push/pull is comparable between loops."""

    straight = steps % 2 == 0
    for name, mask in (
        ("kick", straight & (roles == "kick")),
        ("beat", steps % 4 == 0),
    ):
        if mask.sum() >= 2:
            return name, float(np.median(ticks[mask]))
    return "median", 0.0


def _stats(ticks: np.ndarray, ms: float) -> OffsetStats:
    p10, p90 = np.percentile(ticks, (10, 90))
    values = (ticks.mean(), np.median(ticks), ticks.std(), p10, p90)
    bins = np.clip(np.rint(ticks), -MAX_TICKS, MAX_TICKS).astype(int) + MAX_TICKS
    return OffsetStats(
        ticks.size, *(float(v) for v in values), *(float(v * ms) for v in values),
        histogram=tuple(int(n) for n in np.bincount(bins, minlength=2 * MAX_TICKS + 1)),
    )


def _summarise(
    events: tuple[LoopEvent, ...], *, bpm: float, lag_ms: float, anchor: str, bars: int,
    observable: int,
) -> LoopAnalysis:
    role = np.array([event.role for event in events])
    ticks = np.array([event.offset_ticks for event in events])
    level = np.array([event.level_db for event in events])
    position = np.array([event.position for event in events])
    bar = np.array([event.bar for event in events])
    swung = position % 2 == 1
    present = [name for name in ROLES if (role == name).any()]

    # Within a role, so a late snare or an early hat is not read as swing.
    main = ~((role == "snare") & (level <= GHOST_DB))
    differences, weights = [], []
    push_pull = {}
    for name in present:
        on, off = ticks[main & (role == name) & ~swung], ticks[main & (role == name) & swung]
        if on.size:
            push_pull[name] = float(np.median(on))
        if on.size >= 2 and off.size >= 2:
            differences.append(float(np.median(off) - np.median(on)))
            weights.append(min(on.size, off.size))
    swing = float(np.average(differences, weights=weights)) if weights else None

    drag = None
    ghosts = ~main
    if ghosts.sum() >= 2 and "snare" in push_pull:
        shift = ticks[ghosts] - push_pull["snare"] - swung[ghosts] * (swing or 0.0)
        drag = float(np.median(shift))

    remainder = ticks - np.where(ghosts, drag or 0.0, 0.0)
    level_rest = level.copy()
    cells = {name: 0 for name in present}
    for name in present:
        for cell in np.unique(position[role == name]):
            for group in (main, ghosts):
                mask = (role == name) & (position == cell)
                if not (mask & group).any():
                    continue
                level_rest[mask & group] -= np.median(level[mask & group])
            remainder[mask] -= np.median(remainder[mask])
            cells[name] += 1

    drift = None
    if bars >= DRIFT_BARS:
        phrase = bar % DRIFT_BARS
        means = [remainder[phrase == b].mean() if (phrase == b).any() else 0.0 for b in range(4)]
        means = np.array(means) - np.mean(means)
        remainder = remainder - means[phrase]
        drift = tuple(float(value) for value in means)

    spread, level_spread, coupling, pairs = {}, {}, {}, []
    for name in present:
        mask = role == name
        free = int(mask.sum()) - cells[name]
        if free < 4:
            continue  # Without repeats there is nothing to vary against.
        x, y = level_rest[mask], remainder[mask]
        level_spread[name] = float(np.sqrt(np.sum(x**2) / free))
        slope = 0.0
        if free >= 12 and x.std() > 0.3 and y.std() > 1e-6:
            if abs(np.corrcoef(x, y)[0, 1]) > 3 / math.sqrt(free):
                slope = float(np.sum(x * y) / np.sum(x**2))
        coupling[name] = slope
        rest = y - slope * x
        spread[name] = float(np.sqrt(np.sum(rest**2) / free))
        if rest.size >= 16 and rest.std() > 1e-6:
            rest = rest - rest.mean()
            pairs.append((np.sum(rest[1:] * rest[:-1]) / np.sum(rest**2), rest.size))
    persistence = None
    if pairs:
        value = np.average([p[0] for p in pairs], weights=[p[1] for p in pairs])
        persistence = float(np.clip(value, 0.0, 0.95))

    even_steps = {e.step for e in events if e.step % 2 == 0 and e.step <= observable}
    aligned = ticks - swung * (swing or 0.0)
    return LoopAnalysis(
        bpm=float(bpm), bars=bars, lag_ms=float(lag_ms), anchor=anchor,
        fit=float(max(0.0, np.cos(2 * np.pi * aligned / TICKS_PER_STEP).mean())),
        events=events,
        roles={name: _stats(ticks[role == name], tick_ms(bpm)) for name in present},
        swing_ticks=swing,
        swing_density=len(even_steps) / max(1, observable // 2),
        ghost_drag=drag, bar_drift=drift, spread=spread, level_spread=level_spread,
        coupling=coupling, persistence=persistence, push_pull=push_pull,
    )
