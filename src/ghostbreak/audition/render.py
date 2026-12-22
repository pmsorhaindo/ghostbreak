"""Pure offline break renderer for kit A/B audition (#80).

Timing facts used here:
- Step length depends on pattern scale (#66): 1X = 15/BPM s, 1/2X = 30/BPM s,
  1/4X = 60/BPM s.
- Micro-timing ticks (#65) convert at 1X as ``60 / (BPM × 96)`` s per tick.
  Tick scaling at 1/2X and 1/4X is **UNKNOWN** on MKII OS 1.40C; this renderer
  documents that and always uses the 1X tick duration.
- Velocity goes through :func:`velocity_to_amp_vol`, then an **approximate**
  VOL→gain proxy (hardware curve uncaptured).
- One voice per track: a new trig cuts the previous voice with a 2 ms fade
  (assumed track monophony; hardware check still open).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ghostbreak.project.bank import velocity_to_amp_vol
from ghostbreak.samples.resample import TARGET_RATE

RENDER_VERSION = 1
SAMPLE_RATE = TARGET_RATE  # 44.1 kHz
FADE_S = 0.002  # 2 ms monophonic cut
LOOPS = 2
# Longest render before voice tails, about 212 MB of mix. The longest pattern at
# the slowest project tempo (64 steps, 1/4X, 30 BPM) takes 256 s.
MAX_RENDER_SECONDS = 300.0

# Seconds of one step at BPM=1 for each Normal scale (#66).
_STEP_SECONDS_PER_BPM: dict[str, float] = {
    "1X": 15.0,
    "1/2X": 30.0,
    "1/4X": 60.0,
}

SCALES = tuple(_STEP_SECONDS_PER_BPM)

TRACK_COUNT = 8  # Octatrack audio tracks; PatternDocument ``MAX_TRACK`` is 7.
CORE_TRACKS = (0, 1, 2, 3)
AUX_TRACKS = (4, 5, 6, 7)
TRACK_ROLES = tuple(range(TRACK_COUNT))

# Track index → kit role. Tracks 0–3 are the generator's core roles. Tracks 4–7
# are the aux tracks and take the alternate of the core role four tracks below.
ROLE_BY_TRACK = {
    0: "kick",
    1: "snare",
    2: "hat",
    3: "perc",
    4: "alt_kick",
    5: "alt_snare",
    6: "alt_hat",
    7: "second_perc",
}
# An aux track whose kit has no alternate plays the core sample it mirrors.
AUX_FALLBACK_ROLE = {track: ROLE_BY_TRACK[track - 4] for track in AUX_TRACKS}


def kit_track_entries(kit: Any) -> dict[int, Any]:
    """Map track → kit entry for every track a manifest :class:`Kit` can voice.

    ``kit`` exposes ``core`` and ``variants`` role maps. Tracks 0–3 use the core
    roles. Tracks 4–7 use their alternate role (``alt_kick``, ``alt_snare``,
    ``alt_hat``, ``second_perc``) and fall back to the core entry they mirror.
    Tracks the kit cannot voice are left out, so they stay silent.
    """

    entries: dict[int, Any] = {}
    for track in CORE_TRACKS:
        entry = kit.core.get(ROLE_BY_TRACK[track])
        if entry is not None:
            entries[track] = entry
    for track in AUX_TRACKS:
        entry = kit.variants.get(ROLE_BY_TRACK[track])
        if entry is None:
            entry = kit.core.get(AUX_FALLBACK_ROLE[track])
        if entry is not None:
            entries[track] = entry
    return entries


def step_duration_s(tempo: float, scale: str = "1X") -> float:
    """Return the length of one step in seconds for ``tempo`` and ``scale``."""

    _check_tempo(tempo)
    if scale not in _STEP_SECONDS_PER_BPM:
        raise ValueError(f"scale must be one of {SCALES}")
    return _STEP_SECONDS_PER_BPM[scale] / float(tempo)


def tick_duration_s(tempo: float) -> float:
    """Return the 1X micro-timing tick duration in seconds.

    Tick scaling at 1/2X and 1/4X is UNKNOWN on 1.40C. Callers at those
    scales must still use this 1X value.
    """

    _check_tempo(tempo)
    return 60.0 / (float(tempo) * 96.0)


def check_render_length(steps: int, tempo: float, scale: str = "1X") -> None:
    """Raise when :data:`LOOPS` loops exceed :data:`MAX_RENDER_SECONDS`.

    Cheap, so callers run it before they decode or synthesise any voice.
    """

    seconds = LOOPS * steps * step_duration_s(tempo, scale)
    if not seconds <= MAX_RENDER_SECONDS:
        raise ValueError(
            f"the render would last {seconds:.4g} s, over the {MAX_RENDER_SECONDS:g} s limit; "
            "use a faster tempo, a faster scale or fewer steps"
        )


def amp_vol_to_gain_approximate(amp_vol: int) -> float:
    """Approximate amp VOL (0–64) → linear gain.

    On the writer, 64 is 0 dB and milestone 1 never boosts past unity. The
    real Octatrack VOL→gain curve is uncaptured, so this uses a simple
    ``10 ** ((vol − 64) / 20)`` proxy and is labelled **approximate**.
    """

    if isinstance(amp_vol, bool) or not isinstance(amp_vol, int):
        raise TypeError("amp_vol must be an integer")
    if not 0 <= amp_vol <= 64:
        raise ValueError("amp_vol must be 0 to 64")
    if amp_vol == 0:
        return 0.0
    return 10.0 ** ((amp_vol - 64) / 20.0)


def velocity_to_gain_approximate(velocity: int) -> float:
    """Map musical velocity 0–127 through ``velocity_to_amp_vol`` then the proxy."""

    return amp_vol_to_gain_approximate(velocity_to_amp_vol(velocity))


def render(
    break_: Any,
    kit: Mapping[int, np.ndarray],
    tempo: float,
    *,
    groove: Mapping[tuple[int, int], int] | None = None,
    scale: str = "1X",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render ``break_`` with in-memory kit voices to float stereo at 44.1 kHz.

    ``kit`` maps track index (0–7; see :data:`ROLE_BY_TRACK`) to float audio of
    shape ``(frames,)`` or ``(frames, channels)``. ``groove`` maps
    ``(track, step)`` to signed #65 ticks; tick duration is always the 1X value
    even when ``scale`` is 1/2X or 1/4X (UNKNOWN on 1.40C).

    Returns float64 stereo ``(frames, 2)``: two full loops plus the longest
    remaining voice tail after the second loop.
    """

    hits = _hits(break_)
    steps = int(getattr(break_, "steps"))
    if steps < 1:
        raise ValueError("break must have at least one step")
    _check_tempo(tempo)
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, (int, np.integer))
        or sample_rate != SAMPLE_RATE
    ):
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}")
    if scale not in _STEP_SECONDS_PER_BPM:
        raise ValueError(f"scale must be one of {SCALES}")
    check_render_length(steps, tempo, scale)
    if not isinstance(kit, Mapping) or not kit:
        raise ValueError("kit must be a non-empty mapping of track → samples")

    for track in kit:
        if isinstance(track, bool) or not isinstance(track, (int, np.integer)):
            raise ValueError(f"kit tracks must be integers 0 to {TRACK_COUNT - 1}")
        if not 0 <= int(track) < TRACK_COUNT:
            raise ValueError(f"kit tracks must be integers 0 to {TRACK_COUNT - 1}")
    voices = {int(track): _stereo(samples) for track, samples in kit.items()}
    step_s = step_duration_s(tempo, scale)
    tick_s = tick_duration_s(tempo)
    step_frames = step_s * sample_rate
    tick_frames = tick_s * sample_rate
    loop_frames = int(round(steps * step_frames))
    if loop_frames < 1:
        raise ValueError("loop length rounds to zero frames")

    offsets = {} if groove is None else dict(groove)
    for key, ticks in offsets.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("groove keys must be (track, step)")
        if isinstance(ticks, bool) or not isinstance(ticks, int):
            raise TypeError("groove ticks must be integers")
        if not -23 <= ticks <= 23:
            raise ValueError("groove ticks must be -23 to 23")

    # Place each hit once per loop.
    events: dict[int, list[tuple[int, float, np.ndarray]]] = {t: [] for t in voices}
    for loop in range(LOOPS):
        loop_origin = loop * loop_frames
        for hit in hits:
            track = int(hit.track)
            if not 0 <= track < TRACK_COUNT:
                raise ValueError(f"hit track {track} outside 0..{TRACK_COUNT - 1}")
            if track not in voices:
                continue
            step = int(hit.step)
            if not 1 <= step <= steps:
                raise ValueError(f"hit step {step} outside 1..{steps}")
            ticks = int(offsets.get((track, step), 0))
            # Step centres on the start of the step (step 1 → t=0).
            onset = loop_origin + int(round((step - 1) * step_frames + ticks * tick_frames))
            if onset < 0:
                onset = 0
            gain = velocity_to_gain_approximate(int(hit.velocity))
            events.setdefault(track, []).append((onset, gain, voices[track]))

    # Longest end sample across tracks (for tail after two loops).
    last_end = 2 * loop_frames
    for track, track_events in events.items():
        track_events.sort(key=lambda item: item[0])
        for index, (onset, _gain, sample) in enumerate(track_events):
            next_onset = (
                track_events[index + 1][0]
                if index + 1 < len(track_events)
                else None
            )
            end = onset + int(sample.shape[0])
            if next_onset is not None:
                fade = max(1, int(round(FADE_S * sample_rate)))
                end = min(end, next_onset + fade)
            last_end = max(last_end, end)

    total = max(2 * loop_frames, last_end)
    mix = np.zeros((total, 2), dtype=np.float64)
    fade_n = max(1, int(round(FADE_S * sample_rate)))

    for track_events in events.values():
        for index, (onset, gain, sample) in enumerate(track_events):
            if gain == 0.0:
                continue
            voice = sample * gain
            next_onset = (
                track_events[index + 1][0]
                if index + 1 < len(track_events)
                else None
            )
            if next_onset is not None and next_onset < onset + voice.shape[0]:
                # Cut at the next trig with a 2 ms fade starting at that trig.
                cut = next_onset - onset
                if cut <= 0:
                    continue
                keep = min(voice.shape[0], cut + fade_n)
                voice = voice[:keep].copy()
                fade_len = keep - cut
                if fade_len > 0:
                    voice[cut:] *= np.linspace(1.0, 0.0, fade_len, endpoint=True)[
                        :, None
                    ]
            _add_at(mix, onset, voice)

    return mix


def _hits(break_: Any) -> Sequence[Any]:
    hits = getattr(break_, "hits", None)
    if hits is None:
        raise TypeError("break must expose a hits sequence")
    if not isinstance(hits, Sequence):
        raise TypeError("break.hits must be a sequence")
    return hits


def _stereo(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        return np.column_stack((audio, audio))
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("kit samples must be mono or stereo")
    if audio.shape[1] == 1:
        return np.column_stack((audio[:, 0], audio[:, 0]))
    return np.ascontiguousarray(audio)


def _add_at(mix: np.ndarray, onset: int, voice: np.ndarray) -> None:
    if onset >= mix.shape[0]:
        return
    end = min(mix.shape[0], onset + voice.shape[0])
    length = end - onset
    mix[onset:end] += voice[:length]


def _check_tempo(tempo: float) -> None:
    if isinstance(tempo, bool) or not isinstance(tempo, (int, float)):
        raise TypeError("tempo must be a number")
    if not math.isfinite(float(tempo)) or float(tempo) <= 0:
        raise ValueError("tempo must be finite and positive")
