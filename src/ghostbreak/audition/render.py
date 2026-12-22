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
  ``atk``/``hold``/``rel`` (AHR, indices 12–14), ``vol`` (explicit AMP VOL,
  index 15) and ``rtrg``/``rtim`` (retrig, indices 4–5) are **inferred** locks
  whose byte-to-unit curves are unverified on MKII OS 1.40C. Their
  approximations here are strictly preview-only and leave unlocked renders
  bit-identical.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ghostbreak.project.bank import velocity_to_amp_vol
from ghostbreak.samples.dsp import _PITCH_BAND, _PITCH_ZEROS, pitch_resample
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
    {"ptch", "atk", "hold", "rel", "rtrg", "rtim", "vol"}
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
# Bounded mix chunk (~1 MiB stereo float64) so long stored voices with many
# lock-varied hits cannot exhaust memory.
_MIX_CHUNK_FRAMES = 65_536
# ln(1000): -60 dB exponential decay factor at normalized t = 1.
_EXP_DECAY_60DB = math.log(1000.0)

# Seconds of one step at BPM=1 for each Normal scale (#66).
_STEP_SECONDS_PER_BPM: dict[str, float] = {
    "1X": 15.0,
    "1/2X": 30.0,
    "1/4X": 60.0,
}
# 1X micro-timing ticks per step for each Normal scale (#65, #66).
_TICKS_PER_STEP: dict[str, int] = {
    "1X": 24,
    "1/2X": 48,
    "1/4X": 96,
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


def _ahr_params(
    *,
    atk: int | None,
    hold: int | None,
    rel: int | None,
    step_frames: float,
    sample_rate: int,
) -> tuple[bool, int, int | None, int | None]:
    """Resolve validated AHR timings without allocating an envelope buffer."""

    atk_val = ATK_DEFAULT if atk is None else _check_lock_byte("atk", atk)
    rel_val = REL_INFINITE if rel is None else _check_lock_byte("rel", rel)
    if hold is None:
        hold_val = 0 if rel_val < REL_INFINITE else HOLD_INFINITE
    else:
        hold_val = _check_lock_byte("hold", hold)

    if atk_val == 0 and (hold_val == HOLD_INFINITE or rel_val == REL_INFINITE):
        return True, 0, None, None

    attack_s = (atk_val / 127.0) ** 2 * 1.0
    attack_frames = int(round(attack_s * sample_rate))
    if hold_val < HOLD_INFINITE and rel_val < REL_INFINITE:
        hold_steps = (hold_val / 126.0) * 16.0
        hold_frames = int(round(hold_steps * step_frames))
        rel_start = attack_frames + hold_frames
        release_s = 0.005 + (rel_val / 126.0) ** 2 * 1.995
        release_frames = max(1, int(round(release_s * sample_rate)))
        return False, attack_frames, rel_start, release_frames
    return False, attack_frames, None, None


def _ahr_envelope_slice(
    start: int,
    stop: int,
    *,
    attack_frames: int,
    rel_start: int | None,
    release_frames: int | None,
) -> np.ndarray:
    """Compute ``ahr_envelope_approximate(...)[start:stop]`` for a bounded slice."""

    env = np.ones(stop - start, dtype=np.float64)
    if stop <= start:
        return env
    if attack_frames > 0 and start < attack_frames:
        a_stop = min(stop, attack_frames)
        env[: a_stop - start] = (
            np.arange(start, a_stop, dtype=np.float64) / float(attack_frames)
        )
    if rel_start is not None and release_frames is not None:
        rel_end = rel_start + release_frames
        if stop > rel_start and start < rel_end:
            r_start = max(start, rel_start)
            r_stop = min(stop, rel_end)
            t = np.arange(r_start - rel_start, r_stop - rel_start, dtype=np.float64) / float(
                release_frames
            )
            decay = (np.exp(-_EXP_DECAY_60DB * t) - 1e-3) / (1.0 - 1e-3)
            env[r_start - start : r_stop - start] *= np.clip(decay, 0.0, 1.0)
        if stop > rel_end:
            z_start = max(start, rel_end)
            env[z_start - start :] = 0.0
    return env


def _ahr_effective_frames(
    frames: int,
    *,
    atk: int | None,
    hold: int | None,
    rel: int | None,
    step_frames: float,
    sample_rate: int,
) -> int:
    """Exact trimmed frame length of :func:`apply_ahr_approximate` in O(1)."""

    if frames <= 0:
        return 0
    if atk is None and hold is None and rel is None:
        return frames
    is_identity, _attack_frames, rel_start, release_frames = _ahr_params(
        atk=atk,
        hold=hold,
        rel=rel,
        step_frames=step_frames,
        sample_rate=sample_rate,
    )
    if is_identity or rel_start is None or release_frames is None:
        return frames
    return max(1, min(frames, rel_start + release_frames))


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
    is_identity, attack_frames, rel_start, release_frames = _ahr_params(
        atk=atk,
        hold=hold,
        rel=rel,
        step_frames=step_frames,
        sample_rate=sample_rate,
    )
    if frames == 0 or is_identity:
        return np.ones(int(frames), dtype=np.float64)
    return _ahr_envelope_slice(
        0,
        int(frames),
        attack_frames=attack_frames,
        rel_start=rel_start,
        release_frames=release_frames,
    )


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
    :func:`rtim_to_steps_approximate`, rounding each cumulative offset rather
    than rounding the single-step interval first. Unverified on MKII OS 1.40C.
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
    interval_frames = rtim_to_steps_approximate(rtim_val) * step_frames
    offsets: list[int] = [0]
    for index in range(1, repeats + 1):
        offset = int(round(index * interval_frames))
        if offset <= offsets[-1]:
            offset = offsets[-1] + 1
        offsets.append(offset)
    return tuple(offsets)


def _retrig_repeat_candidates(
    *,
    loop_origin: int,
    rel_step_base: int,
    rel_ticks_base: int,
    primary_ticks: int,
    onset: int,
    rtrg: int | None,
    rtim: int | None,
    step_frames: float,
    tick_frames: float,
    ticks_per_step: int,
) -> tuple[tuple[float, int], ...]:
    """Return ``(musical_ticks, frame_onset)`` pairs for each retrig repeat.

    Boundaries are compared in musical-time tick coordinates before frame
    rounding so floating-point frame drift cannot leak a repeat onto a
    neighbouring primary hit or loop boundary, while frame onsets stay
    loop-relative like primary hits.
    """

    count = RTRG_OFF if rtrg is None else _check_lock_byte("rtrg", rtrg)
    rtim_val = RTIM_DEFAULT if rtim is None else _check_lock_byte("rtim", rtim)
    repeats = min(count, MAX_RETRIG_REPEATS)
    if repeats == 0:
        return ()
    interval_steps = rtim_to_steps_approximate(rtim_val)
    interval_ticks = interval_steps * ticks_per_step
    candidates: list[tuple[float, int]] = []
    prev = onset
    for index in range(1, repeats + 1):
        repeat_ticks = primary_ticks + index * interval_ticks
        repeat_onset = loop_origin + int(
            round(
                (rel_step_base + index * interval_steps) * step_frames
                + rel_ticks_base * tick_frames
            )
        )
        if repeat_onset <= prev:
            repeat_onset = prev + 1
        candidates.append((repeat_ticks, repeat_onset))
        prev = repeat_onset
    return tuple(candidates)


def _ptch_output_frames(frames_in: int, ptch: int | None) -> int:
    if ptch is None or ptch == PTCH_NEUTRAL:
        return frames_in
    ratio = 2.0 ** (ptch_to_semitones_approximate(ptch) / 12.0)
    return max(1, int(round(frames_in / ratio)))


def _ptch_input_frames_for_output(frames_in: int, ptch: int, need_out: int) -> int:
    """Minimum input prefix of ``frames_in`` yielding exact ``need_out`` repitched frames."""

    if need_out <= 0 or frames_in <= 0:
        return 0
    semitones = ptch_to_semitones_approximate(ptch)
    if semitones == 0.0:
        return min(frames_in, need_out)
    ratio = 2.0 ** (semitones / 12.0)
    full_out = max(1, int(round(frames_in / ratio)))
    if need_out >= full_out:
        return frames_in
    cutoff = 0.5 * _PITCH_BAND * min(1.0, 1.0 / ratio)
    half_width = _PITCH_ZEROS / (2.0 * cutoff)
    reach = int(math.ceil(half_width))
    # Output frame m = need_out - 1 reads input indices up to floor(m * ratio) + reach.
    last_in = int(math.floor((need_out - 1) * ratio)) + reach
    # Ensure round(need_in / ratio) >= need_out so pitch_resample outputs >= need_out frames.
    min_for_len = int(math.ceil((need_out - 0.5) * ratio)) + 1
    return min(frames_in, max(last_in + 1, min_for_len))


def _render_event_chunk(
    base_voice: np.ndarray,
    pos: int,
    stop: int,
    *,
    gain: float,
    has_ahr: bool,
    attack_frames: int,
    rel_start: int | None,
    release_frames: int | None,
    cut: int,
    fade_curve: np.ndarray | None,
) -> np.ndarray:
    """Render ``base_voice[pos:stop]`` with AHR envelope, gain and cut fade."""

    sub = base_voice[pos:stop]
    if has_ahr:
        env = _ahr_envelope_slice(
            pos,
            stop,
            attack_frames=attack_frames,
            rel_start=rel_start,
            release_frames=release_frames,
        )
        chunk = sub * env[:, None]
        chunk *= gain
    else:
        chunk = sub * gain
    if fade_curve is not None and stop > cut:
        f_start = max(pos, cut)
        chunk[f_start - pos : stop - pos] *= fade_curve[
            f_start - cut : stop - cut, None
        ]
    return chunk


def _validate_lock_dict(raw_locks: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(raw_locks, Mapping):
        raise TypeError("step locks must be a mapping")
    validated: dict[str, int] = {}
    for name, val in raw_locks.items():
        if not isinstance(name, str) or not name:
            raise ValueError("lock names must be non-empty strings")
        validated[name] = _check_lock_byte(name, val)
    return validated


def render(
    break_: Any,
    kit: Mapping[int, np.ndarray],
    tempo: float,
    *,
    groove: Mapping[tuple[int, int], int] | None = None,
    locks: (
        Mapping[tuple[int, int], Mapping[str, int]]
        | Sequence[Mapping[str, int] | None]
        | None
    ) = None,
    scale: str = "1X",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render ``break_`` with in-memory kit voices to float stereo at 44.1 kHz.

    ``kit`` maps track index (0–7; see :data:`ROLE_BY_TRACK`) to float audio of
    shape ``(frames,)`` or ``(frames, channels)``. ``groove`` maps
    ``(track, step)`` to signed #65 ticks; tick duration is always the 1X value
    even when ``scale`` is 1/2X or 1/4X (UNKNOWN on 1.40C). ``locks`` optionally
    maps ``(track, step)`` to a mapping of registry lock keys to raw 0–127
    values, or provides a sequence aligned 1-to-1 with ``break_.hits`` to
    preserve per-trig identity when trigs are stacked; preview-only
    approximations apply for ``ptch``, ``atk``, ``hold``, ``rel``, ``rtrg``,
    ``rtim`` and explicit ``vol``.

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
    hit_locks_seq: list[dict[str, int] | None] | None = None
    if locks is not None:
        if isinstance(locks, Mapping):
            for key, raw_locks in locks.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise ValueError("locks keys must be (track, step)")
                validated = _validate_lock_dict(raw_locks)
                if validated:
                    lock_map[(int(key[0]), int(key[1]))] = validated
        elif isinstance(locks, Sequence) and not isinstance(locks, (str, bytes)):
            if len(locks) != len(hits):
                raise ValueError("per-hit locks sequence must match break.hits length")
            hit_locks_seq = []
            for raw_locks in locks:
                if raw_locks is None:
                    hit_locks_seq.append(None)
                else:
                    validated = _validate_lock_dict(raw_locks)
                    hit_locks_seq.append(validated or None)
        else:
            raise TypeError(
                "locks must be a mapping of (track, step) → lock dict or a sequence aligned with hits"
            )

    def _base_voice(
        track: int, ptch: int | None, need_out: int | None = None
    ) -> np.ndarray:
        voice = voices[track]
        if ptch is None or ptch == PTCH_NEUTRAL:
            return voice
        src = voice
        if need_out is not None:
            need_in = _ptch_input_frames_for_output(
                int(voice.shape[0]), ptch, need_out
            )
            if need_in < int(voice.shape[0]):
                src = voice[:need_in]
        return apply_ptch_approximate(src, ptch)

    def _voice_len(
        track: int,
        ptch: int | None,
        atk: int | None,
        hold: int | None,
        rel: int | None,
    ) -> int:
        base_frames = _ptch_output_frames(int(voices[track].shape[0]), ptch)
        return _ahr_effective_frames(
            base_frames,
            atk=atk,
            hold=hold,
            rel=rel,
            step_frames=step_frames,
            sample_rate=sample_rate,
        )

    # Lightweight event descriptors: (onset, gain, track, ptch, atk, hold, rel).
    # Audio slicing and AHR shaping happen on demand in the mix pass so long
    # stored voices never retain per-hit copies across the pattern.
    Event = tuple[int, float, int, int | None, int | None, int | None, int | None]
    Primary = tuple[
        int,
        int,
        int,
        int,
        float,
        int,
        int | None,
        int | None,
        int | None,
        int | None,
        tuple[tuple[float, int], ...],
    ]

    ticks_per_step = _TICKS_PER_STEP[scale]
    primary: dict[int, list[Primary]] = {t: [] for t in voices}
    for loop in range(LOOPS):
        loop_origin = loop * loop_frames
        loop_end = loop_origin + loop_frames
        loop_end_ticks = (loop + 1) * steps * ticks_per_step
        for hit_index, hit in enumerate(hits):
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
            # Keep exact legacy loop-relative rounding so unlocked renders
            # remain bit-identical across all tempos and loop lengths.
            onset = loop_origin + int(
                round((step - 1) * step_frames + ticks * tick_frames)
            )
            if onset < 0:
                onset = 0
                rel_step_base = 0
                rel_ticks_base = 0
                primary_ticks = 0
            else:
                rel_step_base = step - 1
                rel_ticks_base = ticks
                primary_ticks = (loop * steps + (step - 1)) * ticks_per_step + ticks
            step_locks = (
                hit_locks_seq[hit_index]
                if hit_locks_seq is not None
                else lock_map.get((track, step))
            )
            if step_locks and "vol" in step_locks:
                gain = _vol_lock_to_gain_approximate(step_locks["vol"])
            else:
                gain = velocity_to_gain_approximate(int(hit.velocity))
            ptch = step_locks.get("ptch") if step_locks else None
            if ptch == PTCH_NEUTRAL:
                ptch = None
            atk = step_locks.get("atk") if step_locks else None
            hold = step_locks.get("hold") if step_locks else None
            rel = step_locks.get("rel") if step_locks else None
            if step_locks and ("rtrg" in step_locks or "rtim" in step_locks):
                repeat_candidates = _retrig_repeat_candidates(
                    loop_origin=loop_origin,
                    rel_step_base=rel_step_base,
                    rel_ticks_base=rel_ticks_base,
                    primary_ticks=primary_ticks,
                    onset=onset,
                    rtrg=step_locks.get("rtrg"),
                    rtim=step_locks.get("rtim"),
                    step_frames=step_frames,
                    tick_frames=tick_frames,
                    ticks_per_step=ticks_per_step,
                )
            else:
                repeat_candidates = ()
            primary.setdefault(track, []).append(
                (
                    onset,
                    primary_ticks,
                    loop_end,
                    loop_end_ticks,
                    gain,
                    track,
                    ptch,
                    atk,
                    hold,
                    rel,
                    repeat_candidates,
                )
            )

    events: dict[int, list[Event]] = {t: [] for t in voices}
    for track, track_primary in primary.items():
        track_primary.sort(key=lambda item: item[0])
        track_events = events[track]
        for index, (
            onset,
            _primary_ticks,
            loop_end,
            loop_end_ticks,
            gain,
            ev_track,
            ptch,
            atk,
            hold,
            rel,
            repeat_candidates,
        ) in enumerate(track_primary):
            track_events.append((onset, gain, ev_track, ptch, atk, hold, rel))
            if repeat_candidates:
                if index + 1 < len(track_primary):
                    next_onset = track_primary[index + 1][0]
                    next_ticks = track_primary[index + 1][1]
                    stop_onset = min(loop_end, next_onset)
                    stop_ticks = min(loop_end_ticks, next_ticks)
                else:
                    stop_onset = loop_end
                    stop_ticks = loop_end_ticks
                for repeat_ticks, repeat_onset in repeat_candidates:
                    if repeat_ticks >= stop_ticks or repeat_onset >= stop_onset:
                        break
                    track_events.append(
                        (repeat_onset, gain, ev_track, ptch, atk, hold, rel)
                    )

    fade_n = max(1, int(round(FADE_S * sample_rate)))

    # Longest end sample across tracks (for tail after two loops).
    last_end = 2 * loop_frames
    for track_events in events.values():
        track_events.sort(key=lambda item: item[0])
        for index, (onset, _gain, ev_track, ptch, atk, hold, rel) in enumerate(
            track_events
        ):
            next_onset = (
                track_events[index + 1][0]
                if index + 1 < len(track_events)
                else None
            )
            voice_len = _voice_len(ev_track, ptch, atk, hold, rel)
            end = onset + voice_len
            if next_onset is not None:
                end = min(end, next_onset + fade_n)
            last_end = max(last_end, end)

    total = max(2 * loop_frames, last_end)
    mix = np.zeros((total, 2), dtype=np.float64)

    for track, track_events in events.items():
        if not track_events:
            continue
        # Plan audible intervals per event in chronological order so cut-off
        # repitched voices only resample the needed prefix on this track, then
        # group events by pitch so each distinct non-neutral pitch is repitched
        # at most once regardless of event ordering while holding at most one
        # repitched voice in memory at a time. Boundary overlaps (<= fade_n
        # frames at cut transitions) are accumulated in chronological order
        # afterward so floating-point summation remains bit-identical.
        planned: list[
            tuple[
                int,
                float,
                int | None,
                int | None,
                int | None,
                int,
                int,
                int,
                int,
            ]
        ] = []
        groups: dict[int | None, list[int]] = {}
        max_limit_by_ptch: dict[int, int] = {}
        prev_max_end = 0
        for index, (onset, gain, _ev_track, ptch, atk, hold, rel) in enumerate(
            track_events
        ):
            if gain == 0.0:
                continue
            voice_len = _voice_len(track, ptch, atk, hold, rel)
            if voice_len <= 0 or onset >= total:
                continue
            next_onset = (
                track_events[index + 1][0]
                if index + 1 < len(track_events)
                else None
            )
            if next_onset is not None and next_onset < onset + voice_len:
                # Cut at the next trig with a 2 ms fade starting at that trig.
                cut = next_onset - onset
                if cut <= 0:
                    continue
                keep = min(voice_len, cut + fade_n)
                fade_len = keep - cut
            else:
                cut = voice_len
                keep = voice_len
                fade_len = 0

            limit = min(keep, total - onset)
            if limit <= 0:
                continue
            lead_overlap = min(limit, max(0, prev_max_end - onset))
            prev_max_end = max(prev_max_end, onset + limit)
            event_idx = len(planned)
            planned.append(
                (onset, gain, atk, hold, rel, cut, fade_len, limit, lead_overlap)
            )
            groups.setdefault(ptch, []).append(event_idx)
            if ptch is not None and limit > max_limit_by_ptch.get(ptch, 0):
                max_limit_by_ptch[ptch] = limit

        if not planned:
            continue

        defer_overlaps = len(groups) > 1
        deferred: list[list[tuple[int, np.ndarray]]] | None = (
            [[] for _ in range(len(planned))] if defer_overlaps else None
        )

        for ptch, group_indices in groups.items():
            need_out = max_limit_by_ptch.get(ptch) if ptch is not None else None
            base_voice = _base_voice(track, ptch, need_out=need_out)
            base_frames = int(base_voice.shape[0])
            for event_idx in group_indices:
                (
                    onset,
                    gain,
                    atk,
                    hold,
                    rel,
                    cut,
                    fade_len,
                    limit,
                    lead_overlap,
                ) = planned[event_idx]
                eff_limit = min(limit, base_frames)
                if eff_limit <= 0:
                    continue
                has_ahr = atk is not None or hold is not None or rel is not None
                if has_ahr:
                    is_identity, attack_frames, rel_start, release_frames = _ahr_params(
                        atk=atk,
                        hold=hold,
                        rel=rel,
                        step_frames=step_frames,
                        sample_rate=sample_rate,
                    )
                    has_ahr = not is_identity
                else:
                    attack_frames = 0
                    rel_start = None
                    release_frames = None

                fade_curve = (
                    np.linspace(1.0, 0.0, fade_len, endpoint=True)
                    if fade_len > 0
                    else None
                )

                if deferred is None:
                    for pos in range(0, eff_limit, _MIX_CHUNK_FRAMES):
                        stop = min(eff_limit, pos + _MIX_CHUNK_FRAMES)
                        mix[onset + pos : onset + stop] += _render_event_chunk(
                            base_voice,
                            pos,
                            stop,
                            gain=gain,
                            has_ahr=has_ahr,
                            attack_frames=attack_frames,
                            rel_start=rel_start,
                            release_frames=release_frames,
                            cut=cut,
                            fade_curve=fade_curve,
                        )
                    continue

                head_end = min(eff_limit, lead_overlap)
                tail_start = min(eff_limit, cut)
                event_deferred = deferred[event_idx]
                if head_end >= tail_start:
                    event_deferred.append(
                        (
                            onset,
                            _render_event_chunk(
                                base_voice,
                                0,
                                eff_limit,
                                gain=gain,
                                has_ahr=has_ahr,
                                attack_frames=attack_frames,
                                rel_start=rel_start,
                                release_frames=release_frames,
                                cut=cut,
                                fade_curve=fade_curve,
                            ),
                        )
                    )
                else:
                    if head_end > 0:
                        event_deferred.append(
                            (
                                onset,
                                _render_event_chunk(
                                    base_voice,
                                    0,
                                    head_end,
                                    gain=gain,
                                    has_ahr=has_ahr,
                                    attack_frames=attack_frames,
                                    rel_start=rel_start,
                                    release_frames=release_frames,
                                    cut=cut,
                                    fade_curve=fade_curve,
                                ),
                            )
                        )
                    for pos in range(head_end, tail_start, _MIX_CHUNK_FRAMES):
                        stop = min(tail_start, pos + _MIX_CHUNK_FRAMES)
                        mix[onset + pos : onset + stop] += _render_event_chunk(
                            base_voice,
                            pos,
                            stop,
                            gain=gain,
                            has_ahr=has_ahr,
                            attack_frames=attack_frames,
                            rel_start=rel_start,
                            release_frames=release_frames,
                            cut=cut,
                            fade_curve=fade_curve,
                        )
                    if tail_start < eff_limit:
                        event_deferred.append(
                            (
                                onset + tail_start,
                                _render_event_chunk(
                                    base_voice,
                                    tail_start,
                                    eff_limit,
                                    gain=gain,
                                    has_ahr=has_ahr,
                                    attack_frames=attack_frames,
                                    rel_start=rel_start,
                                    release_frames=release_frames,
                                    cut=cut,
                                    fade_curve=fade_curve,
                                ),
                            )
                        )

            del base_voice

        if deferred is not None:
            for slices in deferred:
                for slice_onset, chunk in slices:
                    mix[slice_onset : slice_onset + chunk.shape[0]] += chunk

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
