"""Blind level-matched A/B audition sessions (#80).

Session folders and the ratings log stay under ``data/private/``. The seeded
blind mapping to labels \"1\"/\"2\" is stored separately and revealed only after
each vote. WAV pair export is the primary listening path (Michael, 13 Dec
2026); macOS ``afplay`` remains available as an optional secondary.
"""

from __future__ import annotations

import json
import random
import subprocess
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ghostbreak.audition.features import feature_difference
from ghostbreak.audition.loudness import LUFS_TARGET, level_match
from ghostbreak.audition.ratings import TAGS, VOTES, append_rating
from ghostbreak.audition.render import RENDER_VERSION, SAMPLE_RATE, SCALES, render
from ghostbreak.kits import Kit, kit_id
from ghostbreak.samples.features import CACHE_VERSION, CALIBRATION_VERSION

SESSIONS_ROOT = Path("data/private/audition-sessions")
InputFn = Callable[[str], str]


@dataclass(frozen=True)
class AuditionPair:
    """One A/B comparison: same break, two kits."""

    break_: Any
    kit_a: Kit
    kit_b: Kit
    kit_a_voices: Mapping[int, np.ndarray]
    kit_b_voices: Mapping[int, np.ndarray]
    tempo: float
    style: str
    pattern_seed: int
    bars: int
    scale: str = "1X"
    groove: Mapping[tuple[int, int], int] | None = None
    features_by_sha: Mapping[str, Mapping[str, Any]] | None = None


@dataclass
class Trial:
    """One blinded presentation inside a session."""

    index: int
    pair: AuditionPair
    label_to_kit: dict[str, str]  # "1"/"2" → kit_id
    is_repeat: bool = False
    vote: str | None = None
    tags: list[str] = field(default_factory=list)
    revealed: bool = False


@dataclass
class Session:
    """Private audition session with N pairs plus one repeated pair."""

    session_id: str
    seed: int
    trials: list[Trial]
    root: Path
    lufs_target: float = LUFS_TARGET

    @property
    def mapping_path(self) -> Path:
        return self.root / "blind_mapping.json"

    @property
    def wav_dir(self) -> Path:
        return self.root / "wav"


def build_session(
    pairs: Sequence[AuditionPair],
    seed: int,
    *,
    root: Path | None = None,
    session_id: str | None = None,
) -> Session:
    """Build a session of ``len(pairs)`` unique pairs plus exactly one repeat.

    The repeated pair reuses the same kits and break; only the blind order is
    re-randomised. Mapping is written under the session folder and must not be
    shown until after each vote.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not pairs:
        raise ValueError("session needs at least one pair")
    for pair in pairs:
        if pair.scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")

    rng = random.Random(seed)
    sid = session_id or _new_session_id(rng)
    base = SESSIONS_ROOT if root is None else root
    session_root = base / sid
    if session_root.exists():
        raise ValueError(f"session folder already exists: {sid}")
    session_root.mkdir(parents=True, exist_ok=False)
    (session_root / "wav").mkdir()

    order = list(range(len(pairs)))
    rng.shuffle(order)
    repeat_source = rng.choice(order)

    trials: list[Trial] = []
    mapping: dict[str, Any] = {"session_id": sid, "seed": seed, "trials": []}

    def _add(pair: AuditionPair, *, is_repeat: bool) -> None:
        index = len(trials)
        labels = _blind_labels(pair, rng)
        trial = Trial(
            index=index,
            pair=pair,
            label_to_kit=labels,
            is_repeat=is_repeat,
        )
        trials.append(trial)
        mapping["trials"].append(
            {
                "index": index,
                "is_repeat": is_repeat,
                "kit_a_id": kit_id(pair.kit_a),
                "kit_b_id": kit_id(pair.kit_b),
                "label_to_kit": dict(labels),
            }
        )

    for pair_index in order:
        _add(pairs[pair_index], is_repeat=False)
    # Insert the repeat at a random position among the finished list length+1.
    insert_at = rng.randint(0, len(trials))
    # Build the repeated trial, then splice.
    labels = _blind_labels(pairs[repeat_source], rng)
    repeat_trial = Trial(
        index=-1,
        pair=pairs[repeat_source],
        label_to_kit=labels,
        is_repeat=True,
    )
    trials.insert(insert_at, repeat_trial)
    # Re-number and rebuild mapping in final order.
    mapping["trials"] = []
    for index, trial in enumerate(trials):
        trial.index = index
        mapping["trials"].append(
            {
                "index": index,
                "is_repeat": trial.is_repeat,
                "kit_a_id": kit_id(trial.pair.kit_a),
                "kit_b_id": kit_id(trial.pair.kit_b),
                "label_to_kit": dict(trial.label_to_kit),
            }
        )

    session = Session(session_id=sid, seed=seed, trials=trials, root=session_root)
    session.mapping_path.write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return session


def render_and_export_trial(session: Session, trial: Trial) -> tuple[Path, Path]:
    """Render, level-match and write ``pair_NN_1.wav`` / ``pair_NN_2.wav``."""

    pair = trial.pair
    audio_a = render(
        pair.break_,
        pair.kit_a_voices,
        pair.tempo,
        groove=pair.groove,
        scale=pair.scale,
    )
    audio_b = render(
        pair.break_,
        pair.kit_b_voices,
        pair.tempo,
        groove=pair.groove,
        scale=pair.scale,
    )
    matched = level_match(audio_a, audio_b, SAMPLE_RATE, target_lufs=session.lufs_target)

    id_a = kit_id(pair.kit_a)
    id_b = kit_id(pair.kit_b)
    by_id = {id_a: matched.a, id_b: matched.b}
    paths: dict[str, Path] = {}
    for label in ("1", "2"):
        kit_hash = trial.label_to_kit[label]
        path = session.wav_dir / f"pair_{trial.index:02d}_{label}.wav"
        _write_wav(path, by_id[kit_hash])
        paths[label] = path
    return paths["1"], paths["2"]


def export_session_wavs(session: Session) -> list[tuple[Path, Path]]:
    """Export WAV pairs for every trial. Primary listening path."""

    return [render_and_export_trial(session, trial) for trial in session.trials]


def play_afplay(path: Path) -> None:
    """Optional macOS playback via ``afplay``."""

    subprocess.run(["afplay", str(path)], check=True)


def collect_vote(
    trial: Trial,
    *,
    input_fn: InputFn | None = None,
    stdin: TextIO | None = None,
) -> tuple[str, list[str]]:
    """Read a vote and optional tags; reveal the blind mapping afterwards.

    ``input_fn`` is injectable for tests. When omitted, reads lines from
    ``stdin`` (defaulting to an interactive prompt helper).
    """

    reader = input_fn or (_stdin_reader(stdin) if stdin is not None else input)

    while True:
        raw = reader("vote [1/2/t/x]: ").strip().casefold()
        if raw in VOTES:
            vote = raw
            break
        print(f"invalid vote {raw!r}; choose 1, 2, t or x")

    tags_raw = reader(
        f"tags (comma-separated, optional; {', '.join(sorted(TAGS))}): "
    ).strip()
    tags = _parse_tags(tags_raw)

    trial.vote = vote
    trial.tags = tags
    trial.revealed = True
    print(
        "revealed: "
        + ", ".join(f"{label}={kit_hash[:12]}…" for label, kit_hash in sorted(trial.label_to_kit.items()))
    )
    return vote, tags


def log_trial(
    session: Session,
    trial: Trial,
    *,
    ratings_path: Path | None = None,
) -> Path:
    """Append one validated ratings record for a completed trial."""

    if trial.vote is None or not trial.revealed:
        raise ValueError("vote before logging; mapping is revealed only after the vote")
    pair = trial.pair
    id_a = kit_id(pair.kit_a)
    id_b = kit_id(pair.kit_b)
    play_order = [trial.label_to_kit["1"], trial.label_to_kit["2"]]
    record = {
        "session_id": session.session_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "style": pair.style,
        "bpm": float(pair.tempo),
        "pattern_seed": int(pair.pattern_seed),
        "bars": int(pair.bars),
        "scale": pair.scale,
        "kit_a_id": id_a,
        "kit_b_id": id_b,
        "play_order": play_order,
        "vote": trial.vote,
        "tags": list(trial.tags),
        "render_version": RENDER_VERSION,
        "lufs_target": float(session.lufs_target),
        "cache_version": int(
            max(pair.kit_a.cache_version, pair.kit_b.cache_version, CACHE_VERSION)
        ),
        "calibration_version": int(
            max(
                pair.kit_a.calibration_version,
                pair.kit_b.calibration_version,
                CALIBRATION_VERSION,
            )
        ),
        "feature_difference": feature_difference(
            pair.kit_a, pair.kit_b, pair.features_by_sha
        ),
    }
    return append_rating(record, path=ratings_path)


def count_repeated_pairs(session: Session) -> int:
    """Return how many trials are marked as the consistency repeat."""

    return sum(1 for trial in session.trials if trial.is_repeat)


def _blind_labels(pair: AuditionPair, rng: random.Random) -> dict[str, str]:
    ids = [kit_id(pair.kit_a), kit_id(pair.kit_b)]
    rng.shuffle(ids)
    return {"1": ids[0], "2": ids[1]}


def _parse_tags(raw: str) -> list[str]:
    if not raw:
        return []
    tags: list[str] = []
    for part in raw.split(","):
        tag = part.strip()
        if not tag:
            continue
        if tag not in TAGS:
            raise ValueError(f"unknown tag: {tag!r}")
        if tag not in tags:
            tags.append(tag)
    return tags


def _new_session_id(rng: random.Random) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{rng.randrange(16**6):06x}"


def _stdin_reader(stdin: TextIO) -> InputFn:
    def _read(prompt: str) -> str:
        print(prompt, end="", flush=True)
        line = stdin.readline()
        if line == "":
            raise EOFError("unexpected end of input")
        return line.rstrip("\n")

    return _read


def _write_wav(path: Path, samples: np.ndarray) -> None:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    scale = 32767.0 if peak <= 1.0 else 32767.0 / peak
    pcm = np.clip(np.rint(audio * scale), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(pcm.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def load_blind_mapping(session: Session) -> dict[str, Any]:
    """Read the private blind mapping file (for tests / post-session review)."""

    return json.loads(session.mapping_path.read_text(encoding="utf-8"))
