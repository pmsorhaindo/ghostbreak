"""Blind level-matched A/B audition sessions for PatternDocuments (#104 F1-D).

The pattern counterpart of :mod:`ghostbreak.audition.session`. Candidate pairs
come from the seeded pattern bank; both sides of a pair are rendered with the
same synthetic kit and level-matched, so the listener rates the pattern and
not the loudness or the sound. Votes are appended to the pattern ratings
store (:mod:`ghostbreak.patterns.ratings`) as
:class:`~ghostbreak.patterns.ratings.AuditionPair` records.

Nothing here reads a kit, a pool or a sample. Sessions live under
``data/private/audition-sessions/`` and hold WAVs and the blind mapping only.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ghostbreak.audition.loudness import LUFS_TARGET, level_match
from ghostbreak.audition.pattern_render import (
    BIT_DEPTH,
    FULL_TRACK_ROLES,
    PatternRender,
    encode_render,
    render_pattern_audio,
    store_wav,
    synthetic_kit,
    wav_peak_rms,
)
from ghostbreak.audition.render import RENDER_VERSION, SAMPLE_RATE, SCALES
from ghostbreak.audition.session import (
    SESSIONS_ROOT,
    InputFn,
    _new_session_id,
    _stdin_reader,
)
from ghostbreak.audition.ratings import VOTES
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.ratings import (
    TAGS,
    AuditionPair,
    PatternPreferences,
    PatternRatingError,
    append_pattern_rating,
)
from ghostbreak.patterns.selection import select_active_pairs

MAX_PAIRS = 15
PlayFn = Callable[[Path], None]


@dataclass(frozen=True)
class PatternPair:
    """One candidate comparison: two distinct patterns played at one tempo."""

    pattern_a: PatternDocument
    pattern_b: PatternDocument
    tempo: float
    scale: str = "1X"

    def __post_init__(self) -> None:
        if self.pattern_a.id == self.pattern_b.id:
            raise ValueError("a candidate pair needs two different patterns")
        if self.scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")


@dataclass
class PatternTrial:
    """One blinded presentation inside a session."""

    index: int
    pair: PatternPair
    label_to_pattern: dict[str, str]  # "1"/"2" -> PatternDocument id
    is_repeat: bool = False
    vote: str | None = None
    tags: list[str] = field(default_factory=list)
    revealed: bool = False


@dataclass
class PatternSession:
    """Private pattern audition session: N unique pairs plus one repeat."""

    session_id: str
    seed: int
    trials: list[PatternTrial]
    root: Path
    lufs_target: float = LUFS_TARGET

    @property
    def mapping_path(self) -> Path:
        return self.root / "blind_mapping.json"

    @property
    def wav_dir(self) -> Path:
        return self.root / "wav"


def generate_candidate_pairs(
    seed: int,
    pairs: int,
    *,
    style: str = "jungle",
    groove_intensity: float = 0.5,
    bpm: float | None = None,
    scale: str = "1X",
    active: bool = False,
    model: PatternPreferences | None = None,
) -> list[PatternPair]:
    """Compare neighbours by default, or select informative pairs from 16 draws.

    Active selection uses the supplied fit, or a neutral prior for a cold start.
    Playback tempo defaults to the first pattern's hint.
    """

    if not isinstance(active, bool):
        raise TypeError("active must be a bool")
    if model is not None and not active:
        raise ValueError("model requires active selection")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(pairs, bool) or not isinstance(pairs, int):
        raise TypeError("pairs must be an integer")
    if not 1 <= pairs <= MAX_PAIRS:
        raise ValueError(f"--pairs must be 1 to {MAX_PAIRS}")
    size = MAX_PAIRS + 1 if active else pairs + 1
    bank = generate_pattern_bank(seed, size, [style], groove_intensity=groove_intensity)
    if len({doc.id for doc in bank}) != size:
        raise ValueError(f"style {style!r} did not yield {size} distinct patterns for seed {seed}")
    if active:
        comparisons = select_active_pairs(bank, pairs, seed=seed, model=model)
    else:
        comparisons = list(zip(bank, bank[1:]))
    out = []
    for first, second in comparisons:
        tempo = float(first.bpm_hint) if bpm is None else float(bpm)
        out.append(PatternPair(first, second, tempo, scale))
    return out


def build_pattern_session(
    pairs: Sequence[PatternPair],
    seed: int,
    *,
    root: Path | None = None,
    session_id: str | None = None,
) -> PatternSession:
    """Build a session of ``len(pairs)`` unique pairs plus exactly one repeat.

    The repeat reuses a pair with a fresh blind order, to measure consistency.
    The blind mapping is written to the session folder and must not be shown
    until after each vote.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not pairs:
        raise ValueError("session needs at least one pair")

    rng = random.Random(seed)
    sid = session_id or _new_session_id(rng)
    session_root = (SESSIONS_ROOT if root is None else root) / sid
    if session_root.exists():
        raise ValueError(f"session folder already exists: {sid}")
    session_root.mkdir(parents=True, exist_ok=False)
    (session_root / "wav").mkdir()

    order = list(range(len(pairs)))
    rng.shuffle(order)
    repeat_source = rng.choice(order)

    trials = [
        PatternTrial(0, pairs[i], _blind_labels(pairs[i], rng)) for i in order
    ]
    insert_at = rng.randint(0, len(trials))
    trials.insert(
        insert_at,
        PatternTrial(
            -1, pairs[repeat_source], _blind_labels(pairs[repeat_source], rng), True
        ),
    )
    for index, trial in enumerate(trials):
        trial.index = index

    session = PatternSession(session_id=sid, seed=seed, trials=trials, root=session_root)
    mapping = {
        "session_id": sid,
        "seed": seed,
        "trials": [
            {
                "index": trial.index,
                "is_repeat": trial.is_repeat,
                "pattern_a_id": trial.pair.pattern_a.id,
                "pattern_b_id": trial.pair.pattern_b.id,
                "label_to_pattern": dict(trial.label_to_pattern),
            }
            for trial in trials
        ],
    }
    session.mapping_path.write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return session


def render_and_export_trial(
    session: PatternSession,
    trial: PatternTrial,
    voices: Mapping[int, np.ndarray],
) -> tuple[Path, Path]:
    """Render, level-match and write ``pair_NN_1.wav`` / ``pair_NN_2.wav``."""

    pair = trial.pair
    audio_a = render_pattern_audio(
        pair.pattern_a, voices, tempo=pair.tempo, scale=pair.scale
    )
    audio_b = render_pattern_audio(
        pair.pattern_b, voices, tempo=pair.tempo, scale=pair.scale
    )
    matched = level_match(audio_a, audio_b, SAMPLE_RATE, target_lufs=session.lufs_target)
    by_id = {pair.pattern_a.id: matched.a, pair.pattern_b.id: matched.b}
    paths: dict[str, Path] = {}
    for label in ("1", "2"):
        path = session.wav_dir / f"pair_{trial.index:02d}_{label}.wav"
        path.write_bytes(encode_render(by_id[trial.label_to_pattern[label]]))
        paths[label] = path
    return paths["1"], paths["2"]


@dataclass(frozen=True)
class MatchedRender:
    """Two level-matched renders of one pair, ``a`` for ``pattern_a``.

    ``a.path`` and ``b.path`` are private cache paths; ``lufs_a`` and
    ``lufs_b`` are the measured loudness after matching.
    """

    a: PatternRender
    b: PatternRender
    lufs_a: float
    lufs_b: float
    lufs_target: float


def render_matched_pair(
    pattern_a: PatternDocument,
    pattern_b: PatternDocument,
    kit: Mapping[str, Any] | None = None,
    *,
    tempo: float | None = None,
    scale: str = "1X",
    cache_dir: Path | str | None = None,
    lufs_target: float = LUFS_TARGET,
) -> MatchedRender:
    """Render both patterns with one synthetic kit and tempo, level-match them
    and store each as ``<cache_dir>/<sha256>.wav``.

    ``tempo`` defaults to ``pattern_a.bpm_hint`` for both sides, so only the
    pattern differs. Same inputs give the same files.
    """

    pair = PatternPair(
        pattern_a,
        pattern_b,
        float(pattern_a.bpm_hint) if tempo is None else _tempo(tempo),
        scale,
    )
    voices = synthetic_kit(kit, default_roles=FULL_TRACK_ROLES)
    audio_a = render_pattern_audio(pair.pattern_a, voices, tempo=pair.tempo, scale=scale)
    audio_b = render_pattern_audio(pair.pattern_b, voices, tempo=pair.tempo, scale=scale)
    matched = level_match(audio_a, audio_b, SAMPLE_RATE, target_lufs=lufs_target)

    renders = []
    for document, audio in ((pair.pattern_a, matched.a), (pair.pattern_b, matched.b)):
        data = encode_render(audio)
        peak, rms = wav_peak_rms(data)
        renders.append(
            PatternRender(
                path=store_wav(data, cache_dir),
                sha256=hashlib.sha256(data).hexdigest(),
                pattern_id=document.id,
                tempo=pair.tempo,
                scale=scale,
                frames=int(audio.shape[0]),
                sample_rate=SAMPLE_RATE,
                channels=int(audio.shape[1]),
                bit_depth=BIT_DEPTH,
                duration_s=audio.shape[0] / SAMPLE_RATE,
                rms=rms,
                peak=peak,
                render_version=RENDER_VERSION,
            )
        )
    return MatchedRender(
        a=renders[0],
        b=renders[1],
        lufs_a=float(matched.lufs_a),
        lufs_b=float(matched.lufs_b),
        lufs_target=float(lufs_target),
    )


def _tempo(tempo: object) -> float:
    if isinstance(tempo, bool) or not isinstance(tempo, (int, float)):
        raise TypeError("tempo must be a number")
    if not tempo > 0:
        raise ValueError("tempo must be positive")
    return float(tempo)


def export_pattern_session_wavs(
    session: PatternSession, kit: Mapping[str, Any] | None = None
) -> list[tuple[Path, Path]]:
    """Export WAV pairs for every trial using one synthetic kit spec."""

    voices = synthetic_kit(kit, default_roles=FULL_TRACK_ROLES)
    return [render_and_export_trial(session, trial, voices) for trial in session.trials]


def play_afplay(path: Path) -> None:
    """Optional macOS playback via ``afplay``."""

    subprocess.run(["afplay", str(path)], check=True)


def collect_pattern_vote(
    trial: PatternTrial,
    *,
    input_fn: InputFn | None = None,
    stdin: TextIO | None = None,
) -> tuple[str, list[str]]:
    """Read a vote and optional tags; reveal the blind mapping afterwards.

    ``input_fn`` is injectable for tests. When omitted, lines come from
    ``stdin`` or, failing that, an interactive prompt.
    """

    reader = input_fn or (_stdin_reader(stdin) if stdin is not None else input)
    while True:
        raw = reader("vote [1/2/t/x]: ").strip().casefold()
        if raw in VOTES:
            vote = raw
            break
        print(f"invalid vote {raw!r}; choose 1, 2, t or x")
    tags = _parse_tags(
        reader(f"tags (comma-separated, optional; {', '.join(sorted(TAGS))}): ").strip()
    )
    trial.vote = vote
    trial.tags = tags
    trial.revealed = True
    print(
        "revealed: "
        + ", ".join(
            f"{label}={pattern_id[:12]}…"
            for label, pattern_id in sorted(trial.label_to_pattern.items())
        )
    )
    return vote, tags


def log_pattern_trial(
    session: PatternSession,
    trial: PatternTrial,
    *,
    ratings_path: Path | None = None,
) -> Path:
    """Append one validated record for a completed trial; return the log path."""

    if trial.vote is None or not trial.revealed:
        raise ValueError("vote before logging; mapping is revealed only after the vote")
    rated = AuditionPair(
        pattern_a=trial.pair.pattern_a,
        pattern_b=trial.pair.pattern_b,
        vote=trial.vote,
        play_order=(trial.label_to_pattern["1"], trial.label_to_pattern["2"]),
        session_id=session.session_id,
        tags=tuple(trial.tags),
    )
    return append_pattern_rating(rated, path=ratings_path)


def _blind_labels(pair: PatternPair, rng: random.Random) -> dict[str, str]:
    ids = [pair.pattern_a.id, pair.pattern_b.id]
    rng.shuffle(ids)
    return {"1": ids[0], "2": ids[1]}


def _parse_tags(raw: str) -> list[str]:
    tags: list[str] = []
    for part in raw.split(","):
        tag = part.strip()
        if not tag:
            continue
        if tag not in TAGS:
            raise PatternRatingError(f"unknown tag: {tag!r}")
        if tag not in tags:
            tags.append(tag)
    return tags


__all__ = [
    "MAX_PAIRS",
    "MatchedRender",
    "PatternPair",
    "PatternSession",
    "PatternTrial",
    "build_pattern_session",
    "collect_pattern_vote",
    "export_pattern_session_wavs",
    "generate_candidate_pairs",
    "log_pattern_trial",
    "play_afplay",
    "render_and_export_trial",
    "render_matched_pair",
]
