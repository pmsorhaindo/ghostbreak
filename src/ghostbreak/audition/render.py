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
- **Preview-only lock approximations (#107 F4-F)**: ``ptch`` (index 0),
  ``atk``/``hold``/``rel`` (AHR, indices 12–14) and ``rtrg``/``rtim`` (retrig,
  indices 4–5) are **inferred** locks whose byte-to-unit curves are unverified
  on MKII OS 1.40C. Their approximations here are strictly preview-only and
  leave unlocked renders bit-identical.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ghostbreak.project.bank import velocity_to_amp_vol
from ghostbreak.samples.dsp import pitch_resample
from ghostbreak.samples.resample import TARGET_RATE

RENDER_VERSION = 1
SAMPLE_RATE = TARGET_RATE  # 44.1 kHz
FADE_S = 0.002  # 2 ms monophonic cut
LOOPS = 2
# Longest render before voice tails, about 212 MB of mix. The longest pattern at
# the slowest project tempo (64 steps, 1/4X, 30 BPM) takes 256 s.
MAX_RENDER_SECONDS = 300.0

# Preview-only lock approximations (#107 F4-F). All of these controls have
# LockStatus.INFERRED in lockspec.py; byte-to-unit scaling awaits #67 capture.
PREVIEW_ONLY_LOCK_KEYS: frozenset[str] = frozenset(
    {"ptch", "atk", "hold", "rel", "rtrg", "rtim"}
)
LOCK_APPROXIMATION_NOTE = (
    "preview-only approximation: inferred lock byte-to-unit mappings are "
    "unverified on MKII OS 1.40C"
)
PTCH_NEUTRAL = 64
ATK_DEFAULT = 0
HOLD_INFINITE = 127
REL_INFINITE = 127
RTRG_OFF = 0
RTIM_DEFAULT = 79
MAX_RETRIG_REPEATS = 16
# ln(1000): -60 dB exponential decay factor at normalized t = 1.
_EXP_DECAY_60DB = math.log(1000.0)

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


def _check_lock_byte(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    raw = int(value)
    if not 0 <= raw <= 127:
        raise ValueError(f"{name} must be 0 to 127")
    return raw


def _vol_lock_to_gain_approximate(raw: int) -> float:
    """Preview-only VOL lock (0–127) → linear gain (0–64 matches velocity proxy)."""

    value = _check_lock_byte("vol", raw)
    if value <= 64:
        return amp_vol_to_gain_approximate(value)
    return 10.0 ** ((value - 64) / 20.0)


def ptch_to_semitones_approximate(ptch: int) -> float:
    """Preview-only approximation mapping raw PTCH (0–127) to ±12 semitones.

    Inferred default 64 (``0x40`` in the empty bank's SRC defaults) maps to
    0.0 semitones, 0 to −12.0 and 127 to +12.0. Unverified on MKII OS 1.40C.
    """

    value = _check_lock_byte("ptch", ptch)
    if value == PTCH_NEUTRAL:
        return 0.0
    if value < PTCH_NEUTRAL:
        return ((value - PTCH_NEUTRAL) / float(PTCH_NEUTRAL)) * 12.0
    return ((value - PTCH_NEUTRAL) / float(127 - PTCH_NEUTRAL)) * 12.0


def apply_ptch_approximate(voice: np.ndarray, ptch: int) -> np.ndarray:
    """Preview-only PTCH repitch via band-limited :func:`pitch_resample`.

    Returns ``voice`` unchanged when ``ptch == 64`` (neutral).
    """

    semitones = ptch_to_semitones_approximate(ptch)
    if semitones == 0.0:
        return voice
    return pitch_resample(voice, semitones).samples


def ahr_envelope_approximate(
    frames: int,
    *,
    atk: int | None = None,
    hold: int | None = None,
    rel: int | None = None,
    step_frames: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Preview-only approximation of the AMP ATK / HOLD / REL envelope.

    Unverified on MKII OS 1.40C. Defaults follow the empty bank's AMP page
    (``atk=0``, ``hold=127`` infinite, ``rel=127`` infinite). When ``rel`` is
    locked below 127 without an explicit ``hold``, hold defaults to 0 frames so
    locking ``rel`` alone audibly shapes the decay.
    """

    if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames < 0:
        raise ValueError("frames must be a non-negative integer")
    if step_frames <= 0 or not math.isfinite(step_frames):
        raise ValueError("step_frames must be finite and positive")
    atk_val = ATK_DEFAULT if atk is None else _check_lock_byte("atk", atk)
    rel_val = REL_INFINITE if rel is None else _check_lock_byte("rel", rel)
    if hold is None:
        hold_val = 0 if rel_val < REL_INFINITE else HOLD_INFINITE
    else:
        hold_val = _check_lock_byte("hold", hold)

    env = np.ones(int(frames), dtype=np.float64)
    if frames == 0:
        return env
    if atk_val == 0 and (hold_val == HOLD_INFINITE or rel_val == REL_INFINITE):
        return env

    attack_s = (atk_val / 127.0) ** 2 * 1.0
    attack_frames = int(round(attack_s * sample_rate))
    if attack_frames > 0:
        rise = min(int(frames), attack_frames)
        env[:rise] = np.arange(rise, dtype=np.float64) / float(attack_frames)

    if hold_val < HOLD_INFINITE and rel_val < REL_INFINITE:
        hold_steps = (hold_val / 126.0) * 16.0
        hold_frames = int(round(hold_steps * step_frames))
        rel_start = attack_frames + hold_frames
        if rel_start < frames:
            release_s = 0.005 + (rel_val / 126.0) ** 2 * 1.995
            release_frames = max(1, int(round(release_s * sample_rate)))
            end = min(int(frames), rel_start + release_frames)
            t = np.arange(end - rel_start, dtype=np.float64) / float(release_frames)
            decay = (np.exp(-_EXP_DECAY_60DB * t) - 1e-3) / (1.0 - 1e-3)
            env[rel_start:end] *= np.clip(decay, 0.0, 1.0)
            if end < frames:
                env[end:] = 0.0
    return env


def apply_ahr_approximate(
    voice: np.ndarray,
    *,
    atk: int | None = None,
    hold: int | None = None,
    rel: int | None = None,
    step_frames: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply the preview-only AHR envelope to stereo ``voice``."""

    if atk is None and hold is None and rel is None:
        return voice
    env = ahr_envelope_approximate(
        voice.shape[0],
        atk=atk,
        hold=hold,
        rel=rel,
        step_frames=step_frames,
        sample_rate=sample_rate,
    )
    if bool(np.all(env == 1.0)):
        return voice
    shaped = voice * env[:, None]
    nonzero = np.flatnonzero(env > 0.0)
    if nonzero.size == 0:
        return shaped[:1]
    last = int(nonzero[-1]) + 1
    return shaped[:last]


def rtim_to_steps_approximate(rtim: int) -> float:
    """Preview-only approximation mapping raw RTIM (0–127) to step interval.

    Inferred default 79 (``0x4F`` in the empty bank's SRC defaults) maps to
    1.0 step; 0 maps to 1/16 step and 127 maps to 8.0 steps. Unverified on
    MKII OS 1.40C.
    """

    value = _check_lock_byte("rtim", rtim)
    if value == RTIM_DEFAULT:
        return 1.0
    if value < RTIM_DEFAULT:
        return 2.0 ** (-4.0 * (RTIM_DEFAULT - value) / float(RTIM_DEFAULT))
    return 2.0 ** (3.0 * (value - RTIM_DEFAULT) / float(127 - RTIM_DEFAULT))


def retrig_offsets_approximate(
    *,
    rtrg: int | None = None,
    rtim: int | None = None,
    step_frames: float,
) -> tuple[int, ...]:
    """Preview-only approximation of retrig frame offsets from a hit onset.

    ``rtrg`` 0 or ``None`` emits only the initial hit ``(0,)``. Positive
    ``rtrg`` repeats the hit up to :data:`MAX_RETRIG_REPEATS` times spaced by
    :func:`rtim_to_steps_approximate`. Unverified on MKII OS 1.40C.
    """

    if step_frames <= 0 or not math.isfinite(step_frames):
        raise ValueError("step_frames must be finite and positive")
    count = RTRG_OFF if rtrg is None else _check_lock_byte("rtrg", rtrg)
    if rtim is not None:
        rtim_val = _check_lock_byte("rtim", rtim)
    else:
        rtim_val = RTIM_DEFAULT
    repeats = min(count, MAX_RETRIG_REPEATS)
    if repeats == 0:
        return (0,)
    interval = max(1, int(round(rtim_to_steps_approximate(rtim_val) * step_frames)))
    return tuple(index * interval for index in range(repeats + 1))


def render(
    break_: Any,
    kit: Mapping[int, np.ndarray],
    tempo: float,
    *,
    groove: Mapping[tuple[int, int], int] | None = None,
    locks: Mapping[tuple[int, int], Mapping[str, int]] | None = None,
    scale: str = "1X",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render ``break_`` with in-memory kit voices to float stereo at 44.1 kHz.

    ``kit`` maps track index (0–7; see :data:`ROLE_BY_TRACK`) to float audio of
    shape ``(frames,)`` or ``(frames, channels)``. ``groove`` maps
    ``(track, step)`` to signed #65 ticks; tick duration is always the 1X value
    even when ``scale`` is 1/2X or 1/4X (UNKNOWN on 1.40C). ``locks`` optionally
    maps ``(track, step)`` to a mapping of registry lock keys to raw 0–127
    values; preview-only approximations apply for ``ptch``, ``atk``, ``hold``,
    ``rel``, ``rtrg``, ``rtim`` (and ``vol`` when explicitly locked).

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

    lock_map: dict[tuple[int, int], dict[str, int]] = {}
    if locks is not None:
        if not isinstance(locks, Mapping):
            raise TypeError("locks must be a mapping of (track, step) → lock dict")
        for key, raw_locks in locks.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("locks keys must be (track, step)")
            if not isinstance(raw_locks, Mapping):
                raise TypeError("step locks must be a mapping")
            validated: dict[str, int] = {}
            for name, val in raw_locks.items():
                if not isinstance(name, str) or not name:
                    raise ValueError("lock names must be non-empty strings")
                validated[name] = _check_lock_byte(name, val)
            if validated:
                lock_map[(int(key[0]), int(key[1]))] = validated

    ptch_cache: dict[tuple[int, int], np.ndarray] = {}

    def _voice_for(track: int, step_locks: Mapping[str, int] | None) -> np.ndarray:
        voice = voices[track]
        if not step_locks:
            return voice
        ptch = step_locks.get("ptch")
        if ptch is not None and ptch != PTCH_NEUTRAL:
            cache_key = (track, ptch)
            cached = ptch_cache.get(cache_key)
            if cached is None:
                cached = apply_ptch_approximate(voice, ptch)
                ptch_cache[cache_key] = cached
            voice = cached
        atk = step_locks.get("atk")
        hold = step_locks.get("hold")
        rel = step_locks.get("rel")
        if atk is not None or hold is not None or rel is not None:
            voice = apply_ahr_approximate(
                voice,
                atk=atk,
                hold=hold,
                rel=rel,
                step_frames=step_frames,
                sample_rate=sample_rate,
            )
        return voice

    # Place each primary hit once per loop, then expand any preview-only retrigs
    # without letting retrigs cross the next primary hit or loop boundary.
    primary: dict[int, list[tuple[int, int, float, np.ndarray, tuple[int, ...]]]] = {
        t: [] for t in voices
    }
    for loop in range(LOOPS):
        loop_origin = loop * loop_frames
        loop_end = loop_origin + loop_frames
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
            step_locks = lock_map.get((track, step))
            if step_locks and "vol" in step_locks:
                gain = _vol_lock_to_gain_approximate(step_locks["vol"])
            else:
                gain = velocity_to_gain_approximate(int(hit.velocity))
            voice = _voice_for(track, step_locks)
            if step_locks and ("rtrg" in step_locks or "rtim" in step_locks):
                retrig_deltas = retrig_offsets_approximate(
                    rtrg=step_locks.get("rtrg"),
                    rtim=step_locks.get("rtim"),
                    step_frames=step_frames,
                )
            else:
                retrig_deltas = (0,)
            primary.setdefault(track, []).append(
                (onset, loop_end, gain, voice, retrig_deltas)
            )

    events: dict[int, list[tuple[int, float, np.ndarray]]] = {t: [] for t in voices}
    for track, track_primary in primary.items():
        track_primary.sort(key=lambda item: item[0])
        track_events = events[track]
        for index, (onset, loop_end, gain, voice, retrig_deltas) in enumerate(
            track_primary
        ):
            track_events.append((onset, gain, voice))
            if len(retrig_deltas) > 1:
                next_onset = (
                    track_primary[index + 1][0]
                    if index + 1 < len(track_primary)
                    else None
                )
                stop = loop_end if next_onset is None else min(loop_end, next_onset)
                for delta in retrig_deltas[1:]:
                    repeat_onset = onset + delta
                    if repeat_onset >= stop:
                        break
                    track_events.append((repeat_onset, gain, voice))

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
