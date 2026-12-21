"""CLI tests for #104 F1-D: ``ghostbreak-audition patterns`` and ``ghostbreak-learn --space pattern``.

Synthetic only: candidate patterns come from the seeded generator, audio from
the synthetic kit, and every path lives under pytest's temp directory.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from ghostbreak.audition import cli as audition_cli
from ghostbreak.audition import pattern_cli
from ghostbreak.audition.cli import main as audition_main
from ghostbreak.audition.loudness import integrated_loudness
from ghostbreak.audition.pattern_session import (
    MAX_PAIRS,
    PatternPair,
    build_pattern_session,
    collect_pattern_vote,
    generate_candidate_pairs,
    log_pattern_trial,
)
from ghostbreak.audition.render import SAMPLE_RATE
from ghostbreak.kits.preferences import main as learn_main
from ghostbreak.learning import bt
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.patterns.features import PATTERN_FEATURE_SPACE, pattern_feature_dict
from ghostbreak.patterns.learn import (
    NO_RATINGS_WARNING,
    PATTERN_WEIGHTS_FILE,
    load_pattern_fit,
    top_weights,
)
from ghostbreak.patterns.ratings import (
    PATTERN_RATINGS_FILE,
    AuditionPair,
    PatternRatingStore,
    read_pattern_ratings,
    validate_pattern_rating,
)
from ghostbreak.samples.audio import read_audio

TS = "2026-12-21T12:00:00+00:00"


def _audition(tmp_path: Path, *args: str, answers: list[str] | None = None, **kw) -> int:
    return audition_main(
        ["patterns", *args, "--session-root", str(tmp_path / "sessions")],
        input_fn=_feed(answers or []),
        **kw,
    )


def _records(path: Path) -> list[dict]:
    return read_pattern_ratings(path)


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- candidate pairs ---------------------------------------------------------


def test_candidate_pairs_are_deterministic_and_distinct() -> None:
    first = generate_candidate_pairs(7, 5)
    second = generate_candidate_pairs(7, 5)
    assert [(p.pattern_a.id, p.pattern_b.id) for p in first] == [
        (p.pattern_a.id, p.pattern_b.id) for p in second
    ]
    assert len(first) == 5
    comparisons = {frozenset((p.pattern_a.id, p.pattern_b.id)) for p in first}
    assert len(comparisons) == 5
    assert all(p.pattern_a.id != p.pattern_b.id for p in first)
    assert generate_candidate_pairs(8, 5)[0].pattern_a.id != first[0].pattern_a.id


def test_candidate_pairs_tempo_scale_and_groove() -> None:
    default = generate_candidate_pairs(3, 2)
    assert all(p.tempo == float(p.pattern_a.bpm_hint) for p in default)
    forced = generate_candidate_pairs(3, 2, bpm=140, scale="1/2X")
    assert {p.tempo for p in forced} == {140.0}
    assert {p.scale for p in forced} == {"1/2X"}
    flat = generate_candidate_pairs(3, 2, groove_intensity=0.0)
    assert all(p.pattern_a.groove.source == "none" for p in flat)
    swung = generate_candidate_pairs(3, 2, groove_intensity=1.0)
    assert any(step.micro_ticks for p in swung for t in p.pattern_a.tracks for step in t.steps)


@pytest.mark.parametrize("pairs", [0, -1, MAX_PAIRS + 1])
def test_candidate_pairs_reject_out_of_range_counts(pairs: int) -> None:
    with pytest.raises(ValueError, match="--pairs"):
        generate_candidate_pairs(1, pairs)


def test_candidate_pairs_reject_bad_types_and_styles() -> None:
    with pytest.raises(TypeError):
        generate_candidate_pairs("1", 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate_candidate_pairs(1, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_candidate_pairs(1, 2, style="nope")


def test_pattern_pair_rejects_identical_patterns_and_bad_scale() -> None:
    doc = generate_pattern_bank(1, 2)[0]
    with pytest.raises(ValueError, match="different"):
        PatternPair(doc, doc, 120.0)
    other = generate_pattern_bank(1, 2)[1]
    with pytest.raises(ValueError, match="scale"):
        PatternPair(doc, other, 120.0, "2X")


# --- ghostbreak-audition patterns ----------------------------------------------


def test_patterns_session_round_trip_logs_every_trial(cwd: Path) -> None:
    answers = ["1", "great", "2", "stiff, sloppy", "t", "", "x", "", "1", ""]
    code = _audition(cwd, "--seed", "11", "--pairs", "4", answers=answers)
    assert code == 0

    log = cwd / PATTERN_RATINGS_FILE
    assert log.is_file()
    records = _records(log)
    assert len(records) == 5  # 4 unique + 1 repeat
    assert [r["vote"] for r in records] == ["1", "2", "t", "x", "1"]
    assert records[0]["tags"] == ["great"]
    assert records[1]["tags"] == ["stiff", "sloppy"]
    for record in records:
        validate_pattern_rating(record)
        assert record["pattern_a_id"] != record["pattern_b_id"]
    assert not (cwd / "data/private/ratings/kit-ab.jsonl").exists()

    # Exactly one comparison appears twice (the consistency repeat).
    comparisons = [frozenset((r["pattern_a_id"], r["pattern_b_id"])) for r in records]
    assert len(set(comparisons)) == 4
    assert len(comparisons) - len(set(comparisons)) == 1


def test_patterns_votes_are_resolved_through_the_blind_mapping(cwd: Path) -> None:
    code = _audition(cwd, "--seed", "4", "--pairs", "2", answers=["1", "", "2", "", "1", ""])
    assert code == 0
    mapping = json.loads(next((cwd / "sessions").glob("*/blind_mapping.json")).read_text())
    records = _records(cwd / PATTERN_RATINGS_FILE)
    assert len(records) == len(mapping["trials"]) == 3
    for trial, record in zip(mapping["trials"], records, strict=True):
        assert record["play_order"] == [
            trial["label_to_pattern"]["1"],
            trial["label_to_pattern"]["2"],
        ]
        assert {record["pattern_a_id"], record["pattern_b_id"]} == set(
            trial["label_to_pattern"].values()
        )


def test_patterns_wavs_are_exported_and_level_matched(cwd: Path) -> None:
    code = _audition(cwd, "--seed", "2", "--pairs", "2", "--export-only")
    assert code == 0
    wavs = sorted((cwd / "sessions").glob("*/wav/*.wav"))
    assert len(wavs) == 6  # 3 trials x 2 sides
    assert not (cwd / PATTERN_RATINGS_FILE).exists()
    for first, second in zip(wavs[0::2], wavs[1::2], strict=True):
        a, b = read_audio(first), read_audio(second)
        assert a.info.sample_rate == b.info.sample_rate == SAMPLE_RATE
        assert a.samples.ndim == 2 and a.samples.shape[1] == 2
        assert abs(
            integrated_loudness(a.samples, SAMPLE_RATE)
            - integrated_loudness(b.samples, SAMPLE_RATE)
        ) < 0.1


def test_patterns_export_only_never_reads_input(cwd: Path) -> None:
    def explode(prompt: str) -> str:
        raise AssertionError("export-only must not prompt")

    code = audition_main(
        ["patterns", "--seed", "1", "--pairs", "1", "--export-only",
         "--session-root", str(cwd / "s")],
        input_fn=explode,
    )
    assert code == 0


def test_patterns_playback_hook_plays_both_sides_in_order(cwd: Path) -> None:
    played: list[str] = []
    code = pattern_cli.main(
        ["--seed", "3", "--pairs", "1", "--afplay", "--session-root", str(cwd / "s")],
        input_fn=_feed(["1", "", "2", ""]),
        play_fn=lambda path: played.append(path.name),
    )
    assert code == 0
    assert len(played) == 4  # 2 trials x 2 sides
    assert played[:2] == ["pair_00_1.wav", "pair_00_2.wav"]
    assert played[2:] == ["pair_01_1.wav", "pair_01_2.wav"]


def test_patterns_playback_failure_is_a_clean_error(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(path: Path) -> None:
        raise FileNotFoundError("afplay")

    code = pattern_cli.main(
        ["--seed", "3", "--pairs", "1", "--afplay", "--session-root", str(cwd / "s")],
        input_fn=_feed([]),
        play_fn=broken,
    )
    assert code == 2
    assert "afplay" in capsys.readouterr().err
    assert not (cwd / PATTERN_RATINGS_FILE).exists()


def test_patterns_reads_votes_from_stdin_stream(cwd: Path) -> None:
    code = audition_main(
        ["patterns", "--seed", "6", "--pairs", "1", "--session-root", str(cwd / "s")],
        stdin=io.StringIO("2\nincoherent\nt\n\n"),
    )
    assert code == 0
    records = _records(cwd / PATTERN_RATINGS_FILE)
    assert [r["vote"] for r in records] == ["2", "t"]
    assert records[0]["tags"] == ["incoherent"]


def test_patterns_invalid_vote_reprompts(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _audition(
        cwd, "--seed", "6", "--pairs", "1", answers=["3", "", "1", "", "x", ""]
    )
    assert code == 0
    assert "invalid vote" in capsys.readouterr().out
    assert [r["vote"] for r in _records(cwd / PATTERN_RATINGS_FILE)] == ["1", "x"]


def test_patterns_custom_ratings_path_and_kit_options(cwd: Path) -> None:
    ratings = cwd / "custom" / "pattern-votes.jsonl"
    code = _audition(
        cwd, "--seed", "9", "--pairs", "1", "--ratings", str(ratings),
        "--kit-family", "dark-lofi", "--kit-seed", "3", "--bpm", "150",
        "--scale", "1/2X", "--groove-intensity", "0", "--style", "house",
        answers=["1", "", "2", ""],
    )
    assert code == 0
    assert len(_records(ratings)) == 2
    assert not (cwd / PATTERN_RATINGS_FILE).exists()
    assert {r["pattern_a"]["style"] for r in _records(ratings)} == {"house"}


def test_patterns_same_seed_gives_same_patterns(cwd: Path) -> None:
    first, second = cwd / "a.jsonl", cwd / "b.jsonl"
    for ratings in (first, second):
        code = audition_main(
            ["patterns", "--seed", "5", "--pairs", "3", "--ratings", str(ratings),
             "--session-root", str(cwd / ratings.stem)],
            input_fn=_feed(["1", ""] * 4),
        )
        assert code == 0

    def ids(path: Path) -> set[str]:
        return {r[key] for r in _records(path) for key in ("pattern_a_id", "pattern_b_id")}

    assert ids(first) == ids(second)


def test_patterns_eof_keeps_votes_already_logged(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _audition(cwd, "--seed", "5", "--pairs", "3", answers=["1", "", "2"])
    assert code == 2
    assert "ghostbreak-audition patterns" in capsys.readouterr().err
    assert len(_records(cwd / PATTERN_RATINGS_FILE)) == 1


def test_patterns_unknown_tag_is_an_error(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _audition(cwd, "--seed", "5", "--pairs", "1", answers=["1", "kick-mud"])
    assert code == 2
    assert "unknown tag" in capsys.readouterr().err
    assert not (cwd / PATTERN_RATINGS_FILE).exists()


def test_patterns_refuses_the_kit_ratings_log(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _audition(
        cwd, "--seed", "5", "--pairs", "1",
        "--ratings", "data/private/ratings/kit-ab.jsonl", answers=["1", ""],
    )
    assert code == 2
    assert "kit ratings log" in capsys.readouterr().err
    assert not (cwd / "data/private/ratings/kit-ab.jsonl").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--pairs", "0"],
        ["--pairs", str(MAX_PAIRS + 1)],
        ["--style", "nope"],
        ["--groove-intensity", "1.5"],
        ["--groove-intensity", "-0.1"],
        ["--bpm", "0"],
        ["--bpm", "-120"],
        ["--kit-seed", "-1"],
    ],
)
def test_patterns_invalid_values_exit_2_without_writing(
    cwd: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    code = _audition(cwd, "--seed", "1", *extra, answers=["1", ""] * 20)
    assert code == 2
    assert "ghostbreak-audition patterns:" in capsys.readouterr().err
    assert not (cwd / PATTERN_RATINGS_FILE).exists()


@pytest.mark.parametrize(
    "args",
    [
        [],  # --seed is required
        ["--seed", "x"],
        ["--seed", "1", "--scale", "2X"],
        ["--seed", "1", "--kit-family", "nope"],
        ["--seed", "1", "--bogus"],
        ["--seed", "1", "--kits", "a", "b"],  # kit-only flag
        ["--seed", "1", "--synthetic"],  # kit-only flag
    ],
)
def test_patterns_invalid_flags_are_argparse_errors(
    cwd: Path, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        audition_main(["patterns", *args])
    assert raised.value.code == 2
    assert "usage: ghostbreak-audition patterns" in capsys.readouterr().err


def test_patterns_help_names_the_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        audition_main(["patterns", "--help"])
    assert raised.value.code == 0
    assert "ghostbreak-audition patterns" in capsys.readouterr().out


def test_session_requires_vote_before_logging(cwd: Path) -> None:
    pairs = generate_candidate_pairs(1, 1)
    session = build_pattern_session(pairs, 1, root=cwd / "s")
    with pytest.raises(ValueError, match="vote before logging"):
        log_pattern_trial(session, session.trials[0], ratings_path=cwd / "r.jsonl")
    collect_pattern_vote(session.trials[0], input_fn=_feed(["t", ""]))
    log_pattern_trial(session, session.trials[0], ratings_path=cwd / "r.jsonl")
    assert [r["vote"] for r in _records(cwd / "r.jsonl")] == ["t"]
    with pytest.raises(ValueError, match="already exists"):
        build_pattern_session(pairs, 1, root=cwd / "s", session_id=session.session_id)


def _feed(answers: list[str]):
    feed = iter(answers)

    def read(prompt: str) -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError("unexpected end of input") from None

    return read


# --- kit audition regression -----------------------------------------------------


def test_kit_audition_is_unchanged_by_the_patterns_command(cwd: Path) -> None:
    code = audition_main(
        ["--seed", "11", "--pairs", "3", "--synthetic", "--session-root", str(cwd / "s")],
        input_fn=_feed(["1", ""] * 4),
    )
    assert code == 0
    kit_log = cwd / "data/private/ratings/kit-ab.jsonl"
    assert len(kit_log.read_text(encoding="utf-8").strip().splitlines()) == 4
    assert not (cwd / PATTERN_RATINGS_FILE).exists()


def test_kit_audition_without_seed_still_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        audition_main([])
    assert raised.value.code == 2
    assert "--seed" in capsys.readouterr().err


def test_only_the_first_token_selects_the_patterns_command(cwd: Path) -> None:
    # "patterns" elsewhere in the kit argv is an ordinary (invalid) argument.
    with pytest.raises(SystemExit) as raised:
        audition_main(["--seed", "1", "patterns"])
    assert raised.value.code == 2
    assert audition_cli.PATTERNS_COMMAND == "patterns"


def test_patterns_dispatch_reads_sys_argv(
    cwd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["ghostbreak-audition", "patterns", "--seed", "1", "--pairs", "1",
         "--export-only", "--session-root", str(cwd / "s")],
    )
    assert audition_main() == 0
    assert list((cwd / "s").glob("*/wav/*.wav"))


# --- ghostbreak-learn --space pattern --------------------------------------------


def _doc_bank(count: int = 12, seed: int = 31):
    return generate_pattern_bank(seed, count, ["jungle"], groove_intensity=0.5)


def _write_pairs(path: Path, pairs: list[AuditionPair]) -> Path:
    store = PatternRatingStore(path)
    for pair in pairs:
        store.append(pair)
    return path


def _density_votes(docs, *, flip: bool = False) -> list[AuditionPair]:
    pairs = []
    for index in range(len(docs) - 1):
        a, b = docs[index], docs[index + 1]
        dense_a = (
            pattern_feature_dict(a)["density.overall"]
            >= pattern_feature_dict(b)["density.overall"]
        )
        vote = "1" if dense_a != flip else "2"
        pairs.append(AuditionPair(a, b, vote, session_id="s", timestamp=TS))
    return pairs


def _learn(*args: str) -> int:
    return learn_main(["--space", "pattern", *args])


def test_learn_pattern_writes_weights_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _write_pairs(tmp_path / "votes.jsonl", _density_votes(_doc_bank()))
    out = tmp_path / "data" / "private" / "pattern-weights.json"
    assert _learn("--log", str(log), "--output", str(out)) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    bt.validate_weights_payload(payload, PATTERN_FEATURE_SPACE)
    assert payload["space"] == "pattern"
    assert payload["sample_count"] == 11
    assert set(payload["weights"]) == set(PATTERN_FEATURE_SPACE.keys)
    assert any(value != 0.0 for value in payload["weights"].values())

    captured = capsys.readouterr()
    assert f"wrote {out}" in captured.out
    assert "space=pattern" in captured.out
    assert "samples=11" in captured.out
    assert "held_out_accuracy=" in captured.out
    assert "lambda=" in captured.out
    assert "top positive weights:" in captured.out
    assert "top negative weights:" in captured.out
    assert captured.err == ""
    listed = [line.split()[0] for line in captured.out.splitlines() if line.startswith("  ")]
    assert listed and set(listed) <= set(PATTERN_FEATURE_SPACE.keys)


def test_learn_pattern_top_limits_listed_weights(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _write_pairs(tmp_path / "votes.jsonl", _density_votes(_doc_bank()))
    assert _learn("--log", str(log), "--output", str(tmp_path / "w.json"), "--top", "2") == 0
    out = capsys.readouterr().out
    positive = out.split("top positive weights:")[1].split("top negative weights:")[0]
    negative = out.split("top negative weights:")[1].split("warning")[0]
    assert len([line for line in positive.splitlines() if line.startswith("  ")]) <= 2
    assert len([line for line in negative.splitlines() if line.startswith("  ")]) <= 2


def test_learn_pattern_defaults_use_private_paths(cwd: Path) -> None:
    _write_pairs(cwd / PATTERN_RATINGS_FILE, _density_votes(_doc_bank(5)))
    assert _learn() == 0
    assert (cwd / PATTERN_WEIGHTS_FILE).is_file()
    assert PATTERN_WEIGHTS_FILE.as_posix() == "data/private/pattern-weights.json"
    assert not (cwd / "data/private/kit-weights.json").exists()
    loaded = load_pattern_fit(cwd / PATTERN_WEIGHTS_FILE)
    assert loaded is not None and loaded.space == "pattern"
    assert loaded.sample_count == 4


@pytest.mark.parametrize("make_empty", [True, False], ids=["empty-file", "missing-file"])
def test_learn_pattern_empty_store_writes_the_prior(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], make_empty: bool
) -> None:
    log = tmp_path / "none.jsonl"
    if make_empty:
        log.write_text("", encoding="utf-8")
    out = tmp_path / "w.json"
    assert _learn("--log", str(log), "--output", str(out)) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["sample_count"] == 0
    assert payload["held_out_accuracy"] is None
    assert all(value == 0.0 for value in payload["weights"].values())
    captured = capsys.readouterr()
    assert "samples=0" in captured.out
    assert "(none)" in captured.out
    assert NO_RATINGS_WARNING in captured.err


def test_learn_pattern_all_skips_counts_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = _doc_bank(4)
    pairs = [AuditionPair(docs[i], docs[i + 1], "x", timestamp=TS) for i in range(3)]
    log = _write_pairs(tmp_path / "skips.jsonl", pairs)
    out = tmp_path / "w.json"
    assert _learn("--log", str(log), "--output", str(out)) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["sample_count"] == 0
    assert payload["rejected_count"] == 3
    assert "3 skipped" in capsys.readouterr().out


def test_learn_pattern_counts_ties(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs = _doc_bank(4)
    pairs = _density_votes(docs[:3]) + [AuditionPair(docs[2], docs[3], "t", timestamp=TS)]
    log = _write_pairs(tmp_path / "ties.jsonl", pairs)
    assert _learn("--log", str(log), "--output", str(tmp_path / "w.json")) == 0
    assert "(1 ties)" in capsys.readouterr().out


def test_learn_pattern_warns_when_every_pair_has_identical_features(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _doc_bank(2)[0]
    data = doc.to_dict()
    del data["id"]
    data["provenance"] = {"generator": "twin", "seed": 12345}
    twin = type(doc).from_dict(data)
    assert twin.id != doc.id
    assert pattern_feature_dict(twin) == pattern_feature_dict(doc)
    pair = AuditionPair(doc, twin, "1", timestamp=TS)
    log = _write_pairs(tmp_path / "same.jsonl", [pair])
    assert _learn("--log", str(log), "--output", str(tmp_path / "w.json")) == 0
    assert "identical features" in capsys.readouterr().err


def test_learn_pattern_corrupt_line_fails_unless_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _write_pairs(tmp_path / "votes.jsonl", _density_votes(_doc_bank(4)))
    with log.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    out = tmp_path / "w.json"

    assert _learn("--log", str(log), "--output", str(out)) == 2
    err = capsys.readouterr().err
    assert "line 4" in err and "--skip-corrupt" in err
    assert not out.exists()

    assert _learn("--log", str(log), "--output", str(out), "--skip-corrupt") == 0
    captured = capsys.readouterr()
    assert json.loads(out.read_text(encoding="utf-8"))["sample_count"] == 3
    assert "1 corrupt lines ignored" in captured.out
    assert "corrupt line(s)" in captured.err


def test_learn_pattern_rejects_kit_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kit_line = json.dumps({"session_id": "s", "vote": "1"})
    log = tmp_path / "kit-copy.jsonl"
    log.write_text(kit_line + "\n", encoding="utf-8")
    assert _learn("--log", str(log), "--output", str(tmp_path / "w.json")) == 2
    assert "space" in capsys.readouterr().err


def test_learn_pattern_refuses_the_kit_log_path(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kit_log = cwd / "data/private/ratings/kit-ab.jsonl"
    kit_log.parent.mkdir(parents=True)
    kit_log.write_text("", encoding="utf-8")
    assert _learn("--log", "data/private/ratings/kit-ab.jsonl") == 2
    assert "kit ratings log" in capsys.readouterr().err
    assert not (cwd / PATTERN_WEIGHTS_FILE).exists()


def test_learn_pattern_output_must_be_private(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_pairs(cwd / PATTERN_RATINGS_FILE, _density_votes(_doc_bank(3)))
    assert _learn("--output", "weights.json") == 2
    assert "data/private/" in capsys.readouterr().err
    assert not (cwd / "weights.json").exists()


def test_learn_pattern_prior_file(tmp_path: Path) -> None:
    prior = tmp_path / "prior.json"
    full = PATTERN_FEATURE_SPACE.default_prior()
    prior.write_text(json.dumps({**full, "density.overall": 0.25}), encoding="utf-8")
    out = tmp_path / "w.json"
    assert _learn("--log", str(tmp_path / "none.jsonl"), "--output", str(out),
                  "--prior", str(prior)) == 0
    weights = json.loads(out.read_text(encoding="utf-8"))["weights"]
    assert weights["density.overall"] == 0.25
    assert sum(1 for value in weights.values() if value) == 1

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"weights": {**full, "density.overall": 0.5}}), encoding="utf-8"
    )
    assert _learn("--log", str(tmp_path / "none.jsonl"), "--output", str(out),
                  "--prior", str(wrapped)) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["weights"]["density.overall"] == 0.5


@pytest.mark.parametrize(
    "content", ['{"no.such.feature": 1.0}', "[1, 2]", "{broken", '{"density.overall": "x"}']
)
def test_learn_pattern_bad_prior_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    prior = tmp_path / "prior.json"
    prior.write_text(content, encoding="utf-8")
    assert _learn("--log", str(tmp_path / "x.jsonl"), "--output", str(tmp_path / "w.json"),
                  "--prior", str(prior)) == 2
    assert "ghostbreak-learn:" in capsys.readouterr().err
    assert not (tmp_path / "w.json").exists()


def test_learn_pattern_missing_prior_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _learn("--prior", str(tmp_path / "gone.json"), "--output", str(tmp_path / "w.json")) == 2
    assert "ghostbreak-learn:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args, message",
    [
        (["--space", "bogus"], "invalid choice"),
        (["--space", "pattern", "--calibration", "c.json"], "--calibration"),
        (["--space", "pattern", "--top", "0"], "--top"),
        (["--space", "pattern", "--top", "x"], "invalid int"),
        (["--space", "pattern", "--bogus"], "unrecognized arguments"),
        (["--top", "3"], "--top is only used with --space pattern"),
        (["--space", "kit", "--skip-corrupt"], "--skip-corrupt is only used"),
        (["--skip-corrupt"], "--skip-corrupt is only used"),
    ],
)
def test_learn_invalid_flags_exit_2(
    capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        learn_main(args)
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def test_top_weights_orders_and_limits() -> None:
    weights = {"a": 0.5, "b": 0.5, "c": 0.1, "d": 0.0, "e": -0.3, "f": -0.9, "g": -0.3}
    positive, negative = top_weights(weights, 2)
    assert positive == [("a", 0.5), ("b", 0.5)]
    assert negative == [("f", -0.9), ("e", -0.3)]
    assert top_weights({"z": 0.0}, 3) == ([], [])


def test_load_pattern_fit_absent_is_none(tmp_path: Path) -> None:
    assert load_pattern_fit(tmp_path / "nope.json") is None


def test_load_pattern_fit_rejects_a_kit_document(tmp_path: Path) -> None:
    doc = tmp_path / "kit.json"
    doc.write_text(json.dumps({"space": "kit", "weights": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_pattern_fit(doc)


# --- end to end: rate, then learn ------------------------------------------------


def _oracle(session_root: Path, docs_by_id: dict, score):
    """An input_fn that votes for the higher ``score`` using the blind mapping."""

    state = {"trial": -1}

    def answer(prompt: str) -> str:
        if not prompt.startswith("vote"):
            return ""
        state["trial"] += 1
        mapping = json.loads(next(session_root.glob("*/blind_mapping.json")).read_text())
        labels = mapping["trials"][state["trial"]]["label_to_pattern"]
        first, second = score(docs_by_id[labels["1"]]), score(docs_by_id[labels["2"]])
        return "1" if first > second else "2" if second > first else "t"

    return answer


def test_rate_then_learn_round_trip_recovers_the_rater(
    cwd: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def density(doc) -> float:
        return pattern_feature_dict(doc)["density.overall"]

    total = 0
    for seed in (21, 22, 23):
        pairs = generate_candidate_pairs(seed, 7)
        docs = {
            doc.id: doc for pair in pairs for doc in (pair.pattern_a, pair.pattern_b)
        }
        root = cwd / f"sessions-{seed}"
        code = audition_main(
            ["patterns", "--seed", str(seed), "--pairs", "7", "--session-root", str(root)],
            input_fn=_oracle(root, docs, density),
        )
        assert code == 0
        total += 8
    capsys.readouterr()

    log = cwd / PATTERN_RATINGS_FILE
    assert len(_records(log)) == total

    assert learn_main(["--space", "pattern"]) == 0
    out = capsys.readouterr().out
    assert f"samples={total}" in out

    model = load_pattern_fit(cwd / PATTERN_WEIGHTS_FILE)
    assert model is not None
    assert model.sample_count == total  # no skips; ties are fitted
    assert model.rejected_count == 0

    # The fitted weights prefer the denser pattern on the rated pairs.
    correct = checked = 0
    for pair in PatternRatingStore(log).pairs():
        if pair.is_skip or pair.outcome == 0:
            continue
        winner, loser = (
            (pair.pattern_a, pair.pattern_b) if pair.outcome > 0 else (pair.pattern_b, pair.pattern_a)
        )
        checked += 1
        correct += model.probability_a_preferred(winner, loser) > 0.5
    decisive = sum(r["vote"] in {"1", "2"} for r in _records(log))
    assert checked == decisive >= total - 6
    assert correct / checked >= 0.8


def test_rate_then_learn_reversed_rater_flips_predictions(cwd: Path) -> None:
    def sparsity(doc) -> float:
        return -pattern_feature_dict(doc)["density.overall"]

    pairs = generate_candidate_pairs(40, 10)
    docs = {doc.id: doc for pair in pairs for doc in (pair.pattern_a, pair.pattern_b)}
    root = cwd / "sessions"
    assert audition_main(
        ["patterns", "--seed", "40", "--pairs", "10", "--session-root", str(root)],
        input_fn=_oracle(root, docs, sparsity),
    ) == 0
    assert learn_main(["--space", "pattern"]) == 0
    model = load_pattern_fit(cwd / PATTERN_WEIGHTS_FILE)
    assert model is not None
    dense = min(docs.values(), key=sparsity)
    sparse = max(docs.values(), key=sparsity)
    assert model.probability_a_preferred(sparse, dense) > 0.5


# --- kit learn regression --------------------------------------------------------


def _kit_log(path: Path) -> Path:
    from test_kit_preferences import _base_record, _write_log
    from ghostbreak.audition.features import feature_keys

    dim = len(feature_keys())
    return _write_log(
        path,
        [
            _base_record(kit_a="a" * 64, kit_b="b" * 64, vote="1", delta=[0.3] + [0.0] * (dim - 1)),
            _base_record(kit_a="a" * 64, kit_b="c" * 64, vote="2", delta=[0.0, 0.2] + [0.0] * (dim - 2)),
        ],
    )


def test_kit_learn_default_and_explicit_space_are_byte_identical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_kit_preferences import _calibration

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(_calibration()), encoding="utf-8")
    log = _kit_log(tmp_path / "kit.jsonl")
    plain, explicit = tmp_path / "plain.json", tmp_path / "explicit.json"
    base = ["--log", str(log), "--calibration", str(cal)]
    assert learn_main([*base, "--output", str(plain)]) == 0
    plain_out = capsys.readouterr().out.replace(str(plain), "OUT")
    assert learn_main(["--space", "kit", *base, "--output", str(explicit)]) == 0
    explicit_out = capsys.readouterr().out.replace(str(explicit), "OUT")

    assert plain.read_bytes() == explicit.read_bytes()
    assert plain_out == explicit_out
    payload = json.loads(plain.read_text(encoding="utf-8"))
    assert payload["space"] == "kit"
    assert plain_out.startswith("wrote OUT samples=2 ")
    assert "top positive" not in plain_out


def test_kit_learn_defaults_still_resolve_to_kit_paths(
    cwd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_kit_preferences import _calibration

    cal = cwd / "cal.json"
    cal.write_text(json.dumps(_calibration()), encoding="utf-8")
    _kit_log(cwd / "data/private/ratings/kit-ab.jsonl")
    assert learn_main(["--calibration", str(cal)]) == 0
    assert (cwd / "data/private/kit-weights.json").is_file()
    assert not (cwd / PATTERN_WEIGHTS_FILE).exists()


def test_kit_and_pattern_learning_do_not_share_state(cwd: Path, tmp_path: Path) -> None:
    from test_kit_preferences import _calibration

    cal = cwd / "cal.json"
    cal.write_text(json.dumps(_calibration()), encoding="utf-8")
    _kit_log(cwd / "data/private/ratings/kit-ab.jsonl")
    _write_pairs(cwd / PATTERN_RATINGS_FILE, _density_votes(_doc_bank(4)))
    assert learn_main(["--calibration", str(cal)]) == 0
    assert learn_main(["--space", "pattern"]) == 0
    kit_payload = json.loads((cwd / "data/private/kit-weights.json").read_text())
    pattern_payload = json.loads((cwd / PATTERN_WEIGHTS_FILE).read_text())
    assert kit_payload["space"] == "kit" and pattern_payload["space"] == "pattern"
    assert kit_payload["sample_count"] == 2 and pattern_payload["sample_count"] == 3
    assert set(kit_payload["weights"]).isdisjoint(pattern_payload["weights"])
