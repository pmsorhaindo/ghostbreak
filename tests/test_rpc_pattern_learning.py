"""ghostbreak-rpc ``rating.*``, ``prefs.*`` and ``generate.candidates`` (#104 F1-H)."""

from __future__ import annotations

import json
import logging
import random
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.audition.pattern_session import generate_candidate_pairs, render_matched_pair
from ghostbreak.audition.ratings import RATINGS_FILE, is_path_like
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.features import PATTERN_FEATURE_KEYS, pattern_feature_dict
from ghostbreak.patterns.learn import load_pattern_fit
from ghostbreak.patterns.ratings import (
    AuditionPair,
    PatternRatingStore,
    append_pattern_rating,
    fit_pattern_preferences,
    read_pattern_ratings,
)
from ghostbreak.project.lockregistry import lock_registry
from ghostbreak.rpc import METHODS, Context, RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import (
    INVALID_PARAMS,
    RATINGS_LOG_CORRUPT,
    STORE_ERROR,
    TRIAL_ALREADY_RATED,
    TRIAL_NOT_FOUND,
)
from test_rpc import ROOT, _spawn  # noqa: F401  (shared subprocess helpers)

_VOTE_LOGS: dict[str, bytes] = {}

NEW_METHODS = {
    "rating.pair",
    "rating.vote",
    "rating.list",
    "rating.summary",
    "prefs.fit",
    "prefs.get",
    "prefs.reload",
    "generate.candidates",
}
LEGACY_METHODS = {
    "pattern.render",
    "generate.bank",
    "locks.registry",
    "export.project",
    "preflight.run",
    "kit.layout",
    "kit.chain_preview",
    "process.preview",
    "process.commit",
    "kits.genres",
    "kits.sources.list",
    "kits.sources.set",
    "kits.sources.scan",
    "kits.generate",
    "kits.list",
    "kits.get",
    "kits.delete",
    "kits.evaluate",
    "kits.rate",
    "kits.learn",
}
LIBRARY_METHODS = {
    "patterns.generate_family",
    "patterns.list",
    "patterns.get",
    "patterns.delete",
    "patterns.audition",
    "combo.rate",
    "combo.ratings",
    "banks.preview_plan",
    "banks.build",
}
GROOVE_METHODS = {
    "reference.analyze",
    "groove.list",
    "groove.get",
    "groove.save",
    "groove.delete",
    "groove.apply",
    "groove.match_kits",
}


@pytest.fixture()
def server(tmp_path: Path) -> RpcServer:
    return RpcServer(
        cache_dir=tmp_path / "cache",
        ratings_path=tmp_path / "ratings.jsonl",
        weights_path=tmp_path / "weights.json",
    )


def _call(server: RpcServer, method: str, params: Any = None, id: Any = 1) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": id}
    if params is not None:
        message["params"] = params
    out = server.handle_line(json.dumps(message))
    assert out is not None
    return json.loads(out)


def _ok(server: RpcServer, method: str, params: Any = None) -> dict[str, Any]:
    response = _call(server, method, params)
    assert "error" not in response, response
    return response["result"]


def _code(server: RpcServer, method: str, params: Any = None) -> int:
    response = _call(server, method, params)
    assert "result" not in response, response
    return response["error"]["code"]


def _docs(seed: int = 11, count: int = 8) -> list[PatternDocument]:
    return generate_pattern_bank(seed, count, ["jungle"], groove_intensity=0.5)


def _pair(server: RpcServer, a: PatternDocument, b: PatternDocument, **extra: Any) -> dict[str, Any]:
    return _ok(server, "rating.pair", {"pattern_a": a.to_dict(), "pattern_b": b.to_dict(), **extra})


def _vote_for(server: RpcServer, trial_id: str, winner_id: str, **extra: Any) -> dict[str, Any]:
    """Vote for ``winner_id``. Reads the play order from server state, as a test may."""

    order = server.context.learning.trials[trial_id].play_order
    vote = "1" if order[0] == winner_id else "2"
    return _ok(server, "rating.vote", {"trial_id": trial_id, "vote": vote, **extra})


def _wav_frames(path: str) -> int:
    with wave.open(path, "rb") as handle:
        assert handle.getsampwidth() == 3 and handle.getnchannels() == 2
        return handle.getnframes()


def _replay_votes(server: RpcServer, name: str, vote: Callable[[RpcServer], None]) -> None:
    """Fill the ratings log by voting over RPC once, then reuse that log.

    Each trial renders two level-matched WAVs. Tests that only need a filled log
    share one, written by the real methods in this test process.
    """

    path = server.context.ratings_path
    assert path is not None and not path.exists()
    if name in _VOTE_LOGS:
        path.write_bytes(_VOTE_LOGS[name])
    else:
        vote(server)
        _VOTE_LOGS[name] = path.read_bytes()


def _record_density_votes(server: RpcServer) -> None:
    """A log with the votes of :func:`_vote_on_density`."""

    _replay_votes(server, "density", _vote_on_density)


def _vote_on_density(server: RpcServer) -> list[tuple[PatternDocument, PatternDocument]]:
    """Rate four dense-over-sparse pairs, each in both blind orders."""

    docs = sorted(_docs(), key=lambda d: pattern_feature_dict(d)["density.overall"])
    pairs = [(docs[-1 - i], docs[i]) for i in range(4)]
    for dense, sparse in pairs:
        for blind_seed in (0, 1):
            trial = _pair(server, dense, sparse, blind_seed=blind_seed)
            _vote_for(server, trial["trial_id"], dense.id)
    return pairs


class TestMethodTable:
    def test_new_methods_registered_and_legacy_kept(self) -> None:
        assert NEW_METHODS <= set(METHODS)
        assert LEGACY_METHODS <= set(METHODS)
        assert set(METHODS) == NEW_METHODS | LEGACY_METHODS | LIBRARY_METHODS | GROOVE_METHODS

    def test_targets_are_public_python_functions(self) -> None:
        assert METHODS["rating.pair"].target is render_matched_pair
        assert METHODS["rating.vote"].target is append_pattern_rating
        assert METHODS["prefs.fit"].target is fit_pattern_preferences
        assert METHODS["prefs.get"].target is load_pattern_fit
        assert METHODS["generate.candidates"].target is generate_pattern_bank

    def test_no_binary_writer_is_reachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ghostbreak.project import kitbanks
        from ghostbreak.samples import chain

        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("writer called")

        monkeypatch.setattr(kitbanks, "write_kit_banks", forbidden)
        monkeypatch.setattr(chain, "write_chain", forbidden)
        assert not any(
            word in name for name in NEW_METHODS for word in ("write", "bank", "marker", "lock")
        )


class TestRatingPair:
    def test_active_seed_uses_current_fit_and_remains_blind(self, server: RpcServer) -> None:
        _record_density_votes(server)
        _ok(server, "prefs.fit", {"save": False})
        model = server.context.learning.preferences
        assert model is not None
        expected = generate_candidate_pairs(11, 3, active=True, model=model)[1]
        params = {"seed": 11, "pairs": 3, "index": 1, "blind_seed": 2, "active": True}
        result = _ok(server, "rating.pair", params)
        assert result["source"]["active"] is True
        assert expected.pattern_a.id not in json.dumps(result)
        assert expected.pattern_b.id not in json.dumps(result)
        vote = _ok(server, "rating.vote", {"trial_id": result["trial_id"], "vote": "t"})
        assert vote["pattern_a_id"] == expected.pattern_a.id
        assert vote["pattern_b_id"] == expected.pattern_b.id
        assert _code(server, "rating.pair", {**params, "active": 1}) == INVALID_PARAMS
        assert _code(server, "rating.pair", {
            "pattern_a": expected.pattern_a.to_dict(),
            "pattern_b": expected.pattern_b.to_dict(),
            "active": True,
        }) == INVALID_PARAMS

    def test_seed_mode_is_blind_level_matched_and_cached(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        result = _ok(server, "rating.pair", {"seed": 3, "pairs": 2, "index": 1, "blind_seed": 4})
        pair = generate_candidate_pairs(3, 2)[1]
        text = json.dumps(result)
        assert pair.pattern_a.id not in text and pair.pattern_b.id not in text
        assert result["blind"] is True
        assert result["source"]["mode"] == "seed"
        assert result["votes"] == ["1", "2", "t", "x"]
        assert "great" in result["tags"]
        assert result["tempo"] == pair.tempo and result["scale"] == "1X"
        first, second = result["first"], result["second"]
        assert (first["label"], second["label"]) == ("1", "2")
        for side in (first, second):
            path = Path(side["path"])
            assert path == (tmp_path / "cache").resolve() / f"{side['sha256']}.wav"
            assert _wav_frames(side["path"]) == side["frames"] == first["frames"]
            assert side["bit_depth"] == 24 and side["sample_rate"] == 44100
            assert 0.0 < side["peak"] <= 1.0
        assert first["sha256"] != second["sha256"]
        assert abs(result["lufs"]["first"] - result["lufs"]["second"]) < 0.1
        assert result["lufs"]["target"] == -14.0

    def test_same_params_same_trial_and_files(self, server: RpcServer, tmp_path: Path) -> None:
        params = {"seed": 5, "pairs": 3, "index": 2, "blind_seed": 9}
        first = _ok(server, "rating.pair", params)
        other = RpcServer(cache_dir=tmp_path / "other", ratings_path=tmp_path / "x.jsonl")
        second = _ok(other, "rating.pair", params)
        assert first["trial_id"] == second["trial_id"]
        assert first["first"]["sha256"] == second["first"]["sha256"]
        assert first["second"]["sha256"] == second["second"]["sha256"]

    def test_blind_seed_controls_which_side_plays_first(self, server: RpcServer) -> None:
        by_parity: dict[int, str] = {}
        for blind_seed in range(8):
            result = _ok(server, "rating.pair", {"seed": 2, "blind_seed": blind_seed})
            parity = random.Random(blind_seed).getrandbits(1)
            by_parity.setdefault(parity, result["first"]["sha256"])
            assert result["first"]["sha256"] == by_parity[parity]
        assert len(by_parity) == 2 and len(set(by_parity.values())) == 2

    def test_unseeded_blind_order_still_records_correctly(self, server: RpcServer) -> None:
        a, b = _docs()[:2]
        trial = _pair(server, a, b)
        state = server.context.learning.trials[trial["trial_id"]]
        assert set(state.play_order) == {a.id, b.id}

    def test_explicit_patterns_tempo_scale_kit(self, server: RpcServer) -> None:
        a, b = _docs()[:2]
        result = _pair(
            server,
            a,
            b,
            tempo=140,
            scale="1/2X",
            kit={"kind": "synthetic", "family": "dark-lofi", "seed": 2},
            blind_seed=1,
            session_id="listen-1",
        )
        assert result["source"] == {"mode": "patterns"}
        assert result["tempo"] == 140.0 and result["scale"] == "1/2X"
        assert result["session_id"] == "listen-1"
        plain = _pair(server, a, b, blind_seed=1)
        assert plain["tempo"] == float(a.bpm_hint)
        assert plain["first"]["sha256"] != result["first"]["sha256"]
        direct = render_matched_pair(
            a, b, {"kind": "synthetic", "family": "dark-lofi", "seed": 2},
            tempo=140.0, scale="1/2X", cache_dir=server.context.cache_dir,
        )
        assert {direct.a.sha256, direct.b.sha256} == {
            result["first"]["sha256"],
            result["second"]["sha256"],
        }

    def test_tempo_override_in_seed_mode(self, server: RpcServer) -> None:
        result = _ok(server, "rating.pair", {"seed": 1, "tempo": 120.5, "blind_seed": 0})
        assert result["tempo"] == 120.5

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"seed": 1, "pattern_a": {}, "pattern_b": {}},
            {"pattern_a": {}},
            {"seed": "1"},
            {"seed": True},
            {"seed": 1, "pairs": 0},
            {"seed": 1, "pairs": 16},
            {"seed": 1, "pairs": 2, "index": 2},
            {"seed": 1, "index": -1},
            {"seed": 1, "style": "polka"},
            {"seed": 1, "style": ""},
            {"seed": 1, "groove_intensity": 1.5},
            {"seed": 1, "tempo": 0},
            {"seed": 1, "tempo": -3},
            {"seed": 1, "tempo": "fast"},
            {"seed": 1, "tempo": True},
            {"seed": 1, "scale": "2X"},
            {"seed": 1, "scale": 1},
            {"seed": 1, "blind_seed": -1},
            {"seed": 1, "blind_seed": 1.5},
            {"seed": 1, "session_id": ""},
            {"seed": 1, "session_id": "a/b"},
            {"seed": 1, "session_id": "x" * 65},
            {"seed": 1, "kit": []},
            {"seed": 1, "kit": {"family": "nope"}},
            {"seed": 1, "kit": {"kind": "folder"}},
            {"seed": 1, "extra": 1},
        ],
    )
    def test_invalid_seed_mode_params(self, server: RpcServer, params: dict[str, Any]) -> None:
        assert _code(server, "rating.pair", params) == INVALID_PARAMS

    def test_invalid_explicit_params(self, server: RpcServer) -> None:
        a, b = _docs()[:2]
        assert _code(server, "rating.pair", {"pattern_a": a.to_dict()}) == INVALID_PARAMS
        same = {"pattern_a": a.to_dict(), "pattern_b": a.to_dict()}
        assert _code(server, "rating.pair", same) == INVALID_PARAMS
        both = {"pattern_a": a.to_dict(), "pattern_b": b.to_dict()}
        for extra in ({"pairs": 2}, {"index": 0}, {"style": "jungle"}, {"groove_intensity": 0}):
            assert _code(server, "rating.pair", {**both, **extra}) == INVALID_PARAMS
        assert _code(server, "rating.pair", {**both, "pattern_b": {"schema": "x"}}) == INVALID_PARAMS
        assert _code(server, "rating.pair", {**both, "pattern_b": "nope"}) == INVALID_PARAMS

    def test_pattern_with_path_like_text_is_refused_before_voting(
        self, server: RpcServer
    ) -> None:
        a, b = _docs()[:2]
        bad = b.to_dict()
        bad["style"] = "/etc/passwd"
        params = {"pattern_a": a.to_dict(), "pattern_b": bad}
        assert _code(server, "rating.pair", params) == INVALID_PARAMS
        assert not server.context.learning.trials


class TestRatingVote:
    def test_vote_appends_record_and_reveals_mapping(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        a, b = _docs()[:2]
        trial = _pair(server, a, b, blind_seed=3, session_id="s-1")
        order = server.context.learning.trials[trial["trial_id"]].play_order
        result = _ok(
            server,
            "rating.vote",
            {"trial_id": trial["trial_id"], "vote": "2", "tags": ["great", "stiff"], "notes": "nice"},
        )
        assert result["recorded"] is True
        assert result["revealed"] == {"1": order[0], "2": order[1]}
        assert result["winner_id"] == order[1]
        assert {result["pattern_a_id"], result["pattern_b_id"]} == {a.id, b.id}
        assert result["tags"] == ["great", "stiff"] and result["notes"] == "nice"
        assert result["session_id"] == "s-1" and result["vote"] == "2"

        records = read_pattern_ratings(tmp_path / "ratings.jsonl")
        assert len(records) == 1
        record = records[0]
        assert record["pattern_a_id"] == a.id and record["pattern_b_id"] == b.id
        assert record["play_order"] == list(order)
        assert record["vote"] == "2" and record["session_id"] == "s-1"
        assert record["tags"] == ["great", "stiff"] and record["notes"] == "nice"
        assert record["timestamp"] == result["timestamp"]
        assert (tmp_path / "ratings.jsonl").stat().st_mode & 0o777 == 0o600

    def test_every_vote_value(self, server: RpcServer, tmp_path: Path) -> None:
        a, b = _docs()[:2]
        for index, vote in enumerate(("1", "2", "t", "x")):
            trial = _pair(server, a, b, blind_seed=index, session_id=f"s{index}")
            result = _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": vote})
            assert result["vote"] == vote
            assert (result["winner_id"] is None) == (vote in {"t", "x"})
        votes = [r["vote"] for r in read_pattern_ratings(tmp_path / "ratings.jsonl")]
        assert votes == ["1", "2", "t", "x"]

    def test_vote_is_append_only(self, server: RpcServer, tmp_path: Path) -> None:
        a, b = _docs()[:2]
        log = tmp_path / "ratings.jsonl"
        trial = _pair(server, a, b, blind_seed=0)
        _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1"})
        before = log.read_bytes()
        trial = _pair(server, a, b, blind_seed=1)
        _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": "t"})
        assert log.read_bytes().startswith(before)

    def test_unknown_trial(self, server: RpcServer) -> None:
        response = _call(server, "rating.vote", {"trial_id": "nope", "vote": "1"})
        assert response["error"]["code"] == TRIAL_NOT_FOUND
        assert response["error"]["message"] == "Trial not found"
        assert "detail" in response["error"]["data"]

    def test_double_vote_is_rejected_and_not_logged(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        a, b = _docs()[:2]
        trial = _pair(server, a, b, blind_seed=0)
        _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1"})
        params = {"trial_id": trial["trial_id"], "vote": "2"}
        assert _code(server, "rating.vote", params) == TRIAL_ALREADY_RATED
        assert len(read_pattern_ratings(tmp_path / "ratings.jsonl")) == 1
        _pair(server, a, b, blind_seed=0)
        assert "result" in _call(server, "rating.vote", params)

    @pytest.mark.parametrize(
        "extra",
        [
            {"vote": "3"},
            {"vote": 1},
            {"vote": None},
            {"vote": "1", "tags": "great"},
            {"vote": "1", "tags": ["unknown-tag"]},
            {"vote": "1", "tags": [1]},
            {"vote": "1", "notes": 5},
            {"vote": "1", "notes": "x" * 1001},
            {"vote": "1", "extra": 1},
        ],
    )
    def test_invalid_vote_params_leave_trial_open(
        self, server: RpcServer, tmp_path: Path, extra: dict[str, Any]
    ) -> None:
        a, b = _docs()[:2]
        trial = _pair(server, a, b, blind_seed=0)
        assert _code(server, "rating.vote", {"trial_id": trial["trial_id"], **extra}) == INVALID_PARAMS
        assert not (tmp_path / "ratings.jsonl").exists()
        assert not server.context.learning.trials[trial["trial_id"]].voted

    def test_missing_and_mistyped_trial_id(self, server: RpcServer) -> None:
        assert _code(server, "rating.vote", {"vote": "1"}) == INVALID_PARAMS
        assert _code(server, "rating.vote", {"trial_id": 5, "vote": "1"}) == INVALID_PARAMS
        assert _code(server, "rating.vote", {"trial_id": "x"}) == INVALID_PARAMS
        assert _code(server, "rating.vote", []) == INVALID_PARAMS

    def test_unwritable_log_is_a_store_error_and_trial_stays_open(self, tmp_path: Path) -> None:
        broken = RpcServer(cache_dir=tmp_path / "cache", ratings_path=tmp_path)
        a, b = _docs()[:2]
        trial = _pair(broken, a, b, blind_seed=0)
        response = _call(broken, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1"})
        assert response["error"]["code"] == STORE_ERROR
        assert str(tmp_path) not in json.dumps(response)
        assert not broken.context.learning.trials[trial["trial_id"]].voted

    def test_kit_log_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        kit = RpcServer(cache_dir=tmp_path / "cache", ratings_path=RATINGS_FILE)
        a, b = _docs()[:2]
        trial = _pair(kit, a, b, blind_seed=0)
        assert _code(kit, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1"}) == STORE_ERROR
        assert _code(kit, "rating.summary", {}) == STORE_ERROR
        assert _code(kit, "prefs.fit", {}) == STORE_ERROR
        assert not (tmp_path / RATINGS_FILE).exists()

    def test_trial_registry_is_bounded(self, server: RpcServer) -> None:
        from ghostbreak.rpc import pattern_learning

        state = server.context.learning
        a, b = _docs()[:2]
        for index in range(pattern_learning.MAX_TRIALS + 5):
            state.add_trial(
                pattern_learning.Trial(f"t{index}", a, b, (a.id, b.id), "rpc")
            )
        assert len(state.trials) == pattern_learning.MAX_TRIALS
        assert "t0" not in state.trials and f"t{pattern_learning.MAX_TRIALS + 4}" in state.trials


class TestRatingListAndSummary:
    def _populate(self, server: RpcServer) -> None:
        _replay_votes(server, "mixed", self._vote)

    def _vote(self, server: RpcServer) -> None:
        docs = _docs()
        votes = [("1", ["great"]), ("2", []), ("t", ["stiff", "great"]), ("x", []), ("1", [])]
        for index, (vote, tags) in enumerate(votes):
            trial = _pair(
                server, docs[index], docs[index + 1], blind_seed=index, session_id=f"s{index % 2}"
            )
            _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": vote, "tags": tags})

    def test_empty_log(self, server: RpcServer) -> None:
        listing = _ok(server, "rating.list")
        assert listing["total"] == 0 and listing["records"] == [] and listing["returned"] == 0
        summary = _ok(server, "rating.summary")
        assert summary["total"] == 0 and summary["first_timestamp"] is None
        assert summary["votes"] == {"1": 0, "2": 0, "t": 0, "x": 0}

    def test_defaults_do_not_create_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        default = RpcServer(cache_dir=tmp_path / "cache")
        assert _ok(default, "rating.summary")["total"] == 0
        assert _ok(default, "prefs.get")["available"] is False
        assert not (tmp_path / "data").exists()

    def test_summary_counts(self, server: RpcServer) -> None:
        self._populate(server)
        summary = _ok(server, "rating.summary")
        assert summary["total"] == 5
        assert summary["votes"] == {"1": 2, "2": 1, "t": 1, "x": 1}
        assert (summary["fitted"], summary["ties"], summary["skipped"]) == (4, 1, 1)
        assert summary["tags"]["great"] == 2 and summary["tags"]["stiff"] == 1
        assert set(summary["tags"]) >= {"too-busy", "weak-groove"}
        assert summary["sessions"] == 2 and summary["patterns"] == 6
        assert summary["first_timestamp"] <= summary["last_timestamp"]
        assert summary["corrupt_count"] == 0 and summary["corrupt_lines"] == []

    def test_list_pages_and_orders(self, server: RpcServer) -> None:
        self._populate(server)
        newest = _ok(server, "rating.list", {"limit": 2})
        assert newest["total"] == 5 and newest["returned"] == 2 and newest["newest_first"] is True
        assert [r["index"] for r in newest["records"]] == [4, 3]
        oldest = _ok(server, "rating.list", {"newest_first": False, "offset": 3, "limit": 10})
        assert [r["index"] for r in oldest["records"]] == [3, 4]
        item = _ok(server, "rating.list", {"newest_first": False, "limit": 1})["records"][0]
        assert set(item) == {
            "index", "session_id", "timestamp", "pattern_a_id", "pattern_b_id",
            "play_order", "vote", "tags", "notes",
        }
        assert item["vote"] == "1" and item["tags"] == ["great"] and item["notes"] is None
        assert len(item["play_order"]) == 2
        assert _ok(server, "rating.list", {"offset": 99})["records"] == []

    def test_list_can_include_pattern_snapshots(self, server: RpcServer) -> None:
        self._populate(server)
        item = _ok(server, "rating.list", {"include_patterns": True, "limit": 1})["records"][0]
        for key in ("pattern_a", "pattern_b"):
            assert PatternDocument.from_dict(item[key]).id == item[f"{key}_id"]

    def test_corrupt_lines_are_counted_not_fatal(self, server: RpcServer, tmp_path: Path) -> None:
        self._populate(server)
        with (tmp_path / "ratings.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("not json\n{}\n")
        summary = _ok(server, "rating.summary")
        assert summary["total"] == 5
        assert summary["corrupt_count"] == 2 and summary["corrupt_lines"] == [6, 7]
        assert _ok(server, "rating.list")["corrupt_count"] == 2

    @pytest.mark.parametrize(
        "params",
        [
            {"limit": 0},
            {"limit": 501},
            {"limit": "5"},
            {"limit": True},
            {"offset": -1},
            {"newest_first": "yes"},
            {"include_patterns": 1},
            {"extra": 1},
        ],
    )
    def test_invalid_list_params(self, server: RpcServer, params: dict[str, Any]) -> None:
        assert _code(server, "rating.list", params) == INVALID_PARAMS

    def test_summary_takes_no_params(self, server: RpcServer) -> None:
        assert _code(server, "rating.summary", {"x": 1}) == INVALID_PARAMS


class TestPrefs:
    def test_get_without_weights(self, server: RpcServer) -> None:
        assert _ok(server, "prefs.get") == {"available": False, "source": None, "space": "pattern"}
        assert _ok(server, "prefs.reload")["available"] is False

    def test_fit_with_no_ratings_returns_prior_and_writes_nothing(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        result = _ok(server, "prefs.fit")
        assert result["counts"] == {"read": 0, "fitted": 0, "ties": 0, "skipped": 0, "corrupt": 0}
        assert result["saved"] is False and result["sample_count"] == 0
        assert set(result["weights"]) == set(PATTERN_FEATURE_KEYS)
        assert all(w == 0.0 for w in result["weights"].values())
        assert result["top_positive"] == [] and result["top_negative"] == []
        assert any("no usable ratings" in w for w in result["warnings"])
        assert not (tmp_path / "weights.json").exists()

    def test_empty_fit_never_replaces_saved_weights(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        _record_density_votes(server)
        _ok(server, "prefs.fit")
        saved = (tmp_path / "weights.json").read_bytes()
        (tmp_path / "ratings.jsonl").unlink()
        result = _ok(server, "prefs.fit")
        assert result["saved"] is False
        assert (tmp_path / "weights.json").read_bytes() == saved

    def test_blind_vote_to_fit_round_trip(self, server: RpcServer, tmp_path: Path) -> None:
        pairs = _vote_on_density(server)  # the real round trip, never a replayed log
        result = _ok(server, "prefs.fit", {"top": 3})
        assert result["available"] is True and result["source"] == "fit"
        assert result["space"] == "pattern"
        assert result["counts"] == {"read": 8, "fitted": 8, "ties": 0, "skipped": 0, "corrupt": 0}
        assert result["sample_count"] == 8 and result["rejected_count"] == 0
        assert result["saved"] is True and result["warnings"] == []
        assert result["consistency"] == 1.0
        assert 0.0 <= result["held_out_accuracy"] <= 1.0
        assert result["lambda"] > 0
        assert result["feature_schema_version"] == 1 and result["calibration_version"] == 1
        assert set(result["weights"]) == set(PATTERN_FEATURE_KEYS)
        assert len(result["top_positive"]) == 3 and len(result["top_negative"]) == 3
        weights = result["weights"]
        assert result["top_positive"] == sorted(
            result["top_positive"], key=lambda r: (-r["weight"], r["feature"])
        )
        assert result["top_positive"][0]["weight"] == max(weights.values()) > 0
        assert result["top_negative"][0]["weight"] == min(weights.values()) < 0

        direct = fit_pattern_preferences(PatternRatingStore(tmp_path / "ratings.jsonl"))
        assert direct.weights == weights
        disk = load_pattern_fit(tmp_path / "weights.json")
        assert disk is not None and disk.weights == weights
        for dense, sparse in pairs:
            assert disk.utility(dense) > disk.utility(sparse)
            assert disk.probability_a_preferred(dense, sparse) > 0.5

        got = _ok(server, "prefs.get", {"top": 3})
        assert got["weights"] == weights and got["source"] == "fit"
        assert got["top_positive"] == result["top_positive"]
        assert "counts" not in got and "saved" not in got

    def test_fit_counts_ties_skips_and_corrupt(self, server: RpcServer, tmp_path: Path) -> None:
        docs = _docs()
        for index, vote in enumerate(("1", "t", "x", "2", "t")):
            trial = _pair(server, docs[index], docs[index + 1], blind_seed=index)
            _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": vote})
        with (tmp_path / "ratings.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("garbage\n")

        response = _call(server, "prefs.fit")
        error = response["error"]
        assert error["code"] == RATINGS_LOG_CORRUPT and error["message"] == "Ratings log corrupt"
        assert error["data"]["corrupt_count"] == 1 and error["data"]["corrupt_lines"] == [6]
        assert "line 6" in error["data"]["detail"] and str(tmp_path) not in json.dumps(error)
        assert not (tmp_path / "weights.json").exists()

        result = _ok(server, "prefs.fit", {"skip_corrupt": True})
        assert result["counts"] == {"read": 5, "fitted": 4, "ties": 2, "skipped": 1, "corrupt": 1}
        assert result["sample_count"] == 4 and result["rejected_count"] == 1
        assert result["saved"] is True

    def test_save_false_keeps_disk_untouched(self, server: RpcServer, tmp_path: Path) -> None:
        _record_density_votes(server)
        result = _ok(server, "prefs.fit", {"save": False})
        assert result["saved"] is False and result["available"] is True
        assert not (tmp_path / "weights.json").exists()
        assert _ok(server, "prefs.get")["weights"] == result["weights"]

    def test_prior_is_honoured(self, server: RpcServer) -> None:
        prior = {key: 0.0 for key in PATTERN_FEATURE_KEYS}
        prior["density.overall"] = 0.5
        result = _ok(server, "prefs.fit", {"prior": prior, "save": False})
        assert result["weights"]["density.overall"] == 0.5
        assert result["top_positive"][0]["feature"] == "density.overall"

    @pytest.mark.parametrize(
        "params",
        [
            {"top": 0},
            {"top": 65},
            {"top": "3"},
            {"skip_corrupt": 1},
            {"save": "no"},
            {"prior": []},
            {"prior": {"density.overall": "x"}},
            {"prior": {"density.overall": True}},
            {"prior": {"not.a.feature": 1.0}},
            {"prior": {"density.overall": 1.0}},
            {"extra": 1},
        ],
    )
    def test_invalid_fit_params(self, server: RpcServer, params: dict[str, Any]) -> None:
        assert _code(server, "prefs.fit", params) == INVALID_PARAMS

    def test_get_and_reload_read_the_weights_file(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        _record_density_votes(server)
        fitted = _ok(server, "prefs.fit")
        fresh = RpcServer(
            cache_dir=tmp_path / "cache",
            ratings_path=tmp_path / "ratings.jsonl",
            weights_path=tmp_path / "weights.json",
        )
        loaded = _ok(fresh, "prefs.get")
        assert loaded["source"] == "disk" and loaded["weights"] == fitted["weights"]
        assert loaded["sample_count"] == 8

        (tmp_path / "weights.json").unlink()
        assert _ok(fresh, "prefs.get")["source"] == "disk"
        reloaded = _ok(fresh, "prefs.reload")
        assert reloaded == {"available": False, "source": None, "space": "pattern"}
        assert _ok(fresh, "prefs.get")["available"] is False

    def test_reload_picks_up_cli_written_weights(self, server: RpcServer, tmp_path: Path) -> None:
        from ghostbreak.patterns.learn import save_pattern_weights

        assert _ok(server, "prefs.get")["available"] is False
        _record_density_votes(server)
        model = fit_pattern_preferences(tmp_path / "ratings.jsonl")
        save_pattern_weights(model, tmp_path / "weights.json")
        reloaded = _ok(server, "prefs.reload", {"top": 2})
        assert reloaded["source"] == "disk" and reloaded["weights"] == dict(model.weights)
        assert len(reloaded["top_positive"]) == 2

    def test_unreadable_weights_are_a_store_error(self, server: RpcServer, tmp_path: Path) -> None:
        weights = tmp_path / "weights.json"
        for bad in ("{not json", json.dumps({"space": "kit", "weights": {}})):
            weights.write_text(bad, encoding="utf-8")
            fresh = RpcServer(cache_dir=tmp_path / "cache", weights_path=weights)
            for method in ("prefs.get", "prefs.reload"):
                response = _call(fresh, method)
                assert response["error"]["code"] == STORE_ERROR
                assert str(tmp_path) not in json.dumps(response)

    def test_unwritable_weights_are_a_store_error(self, server: RpcServer, tmp_path: Path) -> None:
        _record_density_votes(server)
        target = tmp_path / "weights-dir"
        target.mkdir()
        broken = RpcServer(
            cache_dir=tmp_path / "cache",
            ratings_path=tmp_path / "ratings.jsonl",
            weights_path=target,
        )
        assert _code(broken, "prefs.fit", {}) == STORE_ERROR

    @pytest.mark.parametrize("method", ["prefs.get", "prefs.reload"])
    @pytest.mark.parametrize("params", [{"top": 0}, {"top": 65}, {"top": 1.5}, {"x": 1}])
    def test_invalid_get_params(self, server: RpcServer, method: str, params: dict[str, Any]) -> None:
        assert _code(server, method, params) == INVALID_PARAMS


class TestGenerateCandidates:
    def test_unranked_without_preferences(self, server: RpcServer) -> None:
        result = _ok(server, "generate.candidates", {"seed": 4, "count": 5})
        assert result["seed"] == 4 and result["count"] == 5
        assert result["ranked"] is False
        assert result["preferences"] == {"available": False, "source": None, "sample_count": None}
        assert result["warnings"] == []
        assert [c["index"] for c in result["candidates"]] == [0, 1, 2, 3, 4]
        for candidate in result["candidates"]:
            assert candidate["rank"] is None and candidate["score"] is None
            assert candidate["preview"] is None
            doc = PatternDocument.from_dict(candidate["pattern"])
            assert doc.id == candidate["pattern_id"]

    def test_is_seeded_and_matches_the_bank(self, server: RpcServer) -> None:
        params = {"seed": 6, "count": 4, "styles": ["house", "jungle"], "groove": {"intensity": 0}}
        first = _ok(server, "generate.candidates", params)
        again = _ok(server, "generate.candidates", params)
        assert first == again
        bank = _ok(server, "generate.bank", {"seed": 6, "count": 4, "styles": ["house", "jungle"]})
        assert [c["pattern"] for c in first["candidates"]] == bank["patterns"]
        other = _ok(server, "generate.candidates", {**params, "seed": 7})
        assert [c["pattern_id"] for c in other["candidates"]] != [
            c["pattern_id"] for c in first["candidates"]
        ]

    def test_default_groove_adds_micro_timing(self, server: RpcServer) -> None:
        result = _ok(server, "generate.candidates", {"seed": 1, "count": 2})
        assert any(
            step["micro_ticks"]
            for candidate in result["candidates"]
            for track in candidate["pattern"]["tracks"]
            for step in track["steps"]
        )
        flat = _ok(server, "generate.candidates", {"seed": 1, "count": 2, "groove": {"intensity": 0}})
        assert not any(
            step["micro_ticks"]
            for candidate in flat["candidates"]
            for track in candidate["pattern"]["tracks"]
            for step in track["steps"]
        )

    def test_ranked_with_fitted_preferences(self, server: RpcServer, tmp_path: Path) -> None:
        _record_density_votes(server)
        _ok(server, "prefs.fit")
        result = _ok(server, "generate.candidates", {"seed": 8, "count": 8})
        assert result["ranked"] is True
        assert result["preferences"] == {"available": True, "source": "fit", "sample_count": 8}
        candidates = result["candidates"]
        assert [c["rank"] for c in candidates] == list(range(1, 9))
        scores = [c["score"] for c in candidates]
        assert scores == sorted(scores, reverse=True)
        assert sorted(c["index"] for c in candidates) == list(range(8))
        model = load_pattern_fit(tmp_path / "weights.json")
        assert model is not None
        for candidate in candidates:
            doc = PatternDocument.from_dict(candidate["pattern"])
            assert candidate["score"] == pytest.approx(model.utility(doc), abs=1e-12)
        top, bottom = candidates[0], candidates[-1]
        assert top["score"] > bottom["score"]
        density = lambda c: pattern_feature_dict(PatternDocument.from_dict(c["pattern"]))[  # noqa: E731
            "density.overall"
        ]
        assert density(top) > density(bottom)

    def test_rank_false_keeps_generation_order(self, server: RpcServer) -> None:
        _record_density_votes(server)
        _ok(server, "prefs.fit")
        result = _ok(server, "generate.candidates", {"seed": 8, "count": 4, "rank": False})
        assert result["ranked"] is False
        assert [c["index"] for c in result["candidates"]] == [0, 1, 2, 3]
        assert all(c["rank"] is None for c in result["candidates"])

    def test_loads_weights_from_disk_when_nothing_fitted_yet(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        _record_density_votes(server)
        _ok(server, "prefs.fit")
        fresh = RpcServer(cache_dir=tmp_path / "cache", weights_path=tmp_path / "weights.json")
        result = _ok(fresh, "generate.candidates", {"seed": 2, "count": 3})
        assert result["ranked"] is True and result["preferences"]["source"] == "disk"

    def test_zero_weights_do_not_rank(self, server: RpcServer) -> None:
        _ok(server, "prefs.fit", {"save": False})
        result = _ok(server, "generate.candidates", {"seed": 2, "count": 3})
        assert result["ranked"] is False

    def test_unreadable_weights_degrade_to_unranked(self, tmp_path: Path) -> None:
        weights = tmp_path / "weights.json"
        weights.write_text("{broken", encoding="utf-8")
        broken = RpcServer(cache_dir=tmp_path / "cache", weights_path=weights)
        result = _ok(broken, "generate.candidates", {"seed": 2, "count": 3})
        assert result["ranked"] is False and len(result["warnings"]) == 1
        assert str(tmp_path) not in json.dumps(result["warnings"])

    def test_preview_renders_match_pattern_render(self, server: RpcServer) -> None:
        preview = {"kit": {"kind": "synthetic", "family": "bright-clean", "seed": 1}, "tempo": 150}
        result = _ok(
            server, "generate.candidates", {"seed": 3, "count": 2, "preview": preview}
        )
        for candidate in result["candidates"]:
            rendered = candidate["preview"]
            assert Path(rendered["path"]).is_file()
            assert rendered["pattern_id"] == candidate["pattern_id"]
            assert rendered["tempo"] == 150.0
            via_rpc = _ok(
                server,
                "pattern.render",
                {"pattern": candidate["pattern"], "kit": preview["kit"], "tempo": 150},
            )
            assert via_rpc == rendered
        assert result["candidates"][0]["preview"]["sha256"] != result["candidates"][1]["preview"]["sha256"]

    def test_preview_object_may_be_empty(self, server: RpcServer) -> None:
        result = _ok(server, "generate.candidates", {"seed": 3, "count": 1, "preview": {}})
        assert Path(result["candidates"][0]["preview"]["path"]).is_file()

    @pytest.mark.parametrize(
        "params",
        [
            {"count": 0},
            {"count": 17},
            {"count": "3"},
            {"count": True},
            {"count": 2.5},
            {"seed": "1"},
            {"seed": True},
            {"seed": 1.5},
            {"styles": "jungle"},
            {"styles": []},
            {"styles": ["polka"]},
            {"groove": []},
            {"groove": {"extra": 1}},
            {"groove": {"intensity": "high"}},
            {"groove": {"seed": 1.5}},
            {"rank": "yes"},
            {"preview": []},
            {"preview": {"extra": 1}},
            {"preview": {"scale": "9X"}},
            {"preview": {"tempo": "fast"}},
            {"preview": {"kit": {"family": "nope"}}},
            {"extra": 1},
        ],
    )
    def test_invalid_params(self, server: RpcServer, params: dict[str, Any]) -> None:
        assert _code(server, "generate.candidates", params) == INVALID_PARAMS


class TestBackwardCompatibility:
    """The five original methods and the server API are unchanged."""

    def test_legacy_methods_answer_exactly_as_before(self, server: RpcServer) -> None:
        doc = _docs()[0]
        registry = _ok(server, "locks.registry")
        assert registry == json.loads(json.dumps(lock_registry()))

        bank = _ok(server, "generate.bank", {"seed": 9, "count": 3})
        direct = generate_pattern_bank(9, 3)
        assert bank == {"count": 3, "patterns": [d.to_dict() for d in direct]}

        rendered = _ok(server, "pattern.render", {"pattern": doc.to_dict()})
        expected = render_pattern(doc, None, cache_dir=server.context.cache_dir).to_dict()
        assert rendered == expected

        layout = _ok(
            server,
            "kit.layout",
            {"kits": [{"name": "k", "hits": [_hit("kick/a.wav")]}]},
        )
        assert layout["schema"] == "ghostbreak.kit-layout"
        preview = _ok(server, "kit.chain_preview", {})
        assert preview["schema"] == "ghostbreak.slice-playback"

    def test_legacy_param_validation_is_unchanged(self, server: RpcServer) -> None:
        assert _code(server, "locks.registry", {"x": 1}) == INVALID_PARAMS
        assert _code(server, "generate.bank", {"count": 0}) == INVALID_PARAMS
        assert _code(server, "generate.bank", {"nope": 1}) == INVALID_PARAMS
        assert _code(server, "pattern.render", {}) == INVALID_PARAMS
        assert _code(server, "kit.layout", {}) == INVALID_PARAMS
        assert _code(server, "kit.chain_preview", {"bits": 8}) == INVALID_PARAMS

    def test_server_and_context_construction_is_backward_compatible(self, tmp_path: Path) -> None:
        by_keyword = RpcServer(cache_dir=tmp_path)
        by_position = RpcServer(tmp_path)
        assert by_keyword.context.cache_dir == by_position.context.cache_dir == tmp_path
        assert by_keyword.context.ratings_path is None and by_keyword.context.weights_path is None
        assert Context(cache_dir=tmp_path) == Context(cache_dir=tmp_path)
        assert Context().cache_dir is None
        assert RpcServer().context.learning is not RpcServer().context.learning

    def test_legacy_methods_need_no_learning_state(self, tmp_path: Path) -> None:
        bare = RpcServer(cache_dir=tmp_path / "cache", ratings_path=tmp_path)
        assert _ok(bare, "locks.registry")["schema"] == "ghostbreak.locks/1"
        assert _ok(bare, "generate.bank", {"count": 1})["count"] == 1

    def test_cli_flags_are_additive(self) -> None:
        parser = rpc_server.build_parser()
        defaults = parser.parse_args([])
        assert defaults.cache_dir is None and defaults.quiet is False
        assert defaults.ratings is None and defaults.weights is None
        parsed = parser.parse_args(["--cache-dir", "c", "--ratings", "r", "--weights", "w"])
        assert (parsed.ratings, parsed.weights) == (Path("r"), Path("w"))


def _hit(name: str) -> dict[str, Any]:
    return {
        "hit_id": name,
        "frames": 22050,
        "channels": 2,
        "sample_rate": 44100,
        "bits": 16,
        "roles": ["kick"],
        "path": None,
    }


class TestFraming:
    def test_notifications_and_batches(self, server: RpcServer) -> None:
        notification = {"jsonrpc": "2.0", "method": "rating.summary"}
        assert server.handle_line(json.dumps(notification)) is None
        batch = [
            {"jsonrpc": "2.0", "id": 1, "method": "rating.summary"},
            {"jsonrpc": "2.0", "id": 2, "method": "prefs.get"},
            {"jsonrpc": "2.0", "id": 3, "method": "rating.vote", "params": {"vote": "1"}},
        ]
        out = server.handle_line(json.dumps(batch))
        assert out is not None
        responses = json.loads(out)
        assert [r["id"] for r in responses] == [1, 2, 3]
        assert "result" in responses[0] and "result" in responses[1]
        assert responses[2]["error"]["code"] == INVALID_PARAMS

    def test_positional_params_are_invalid(self, server: RpcServer) -> None:
        assert _code(server, "rating.list", [1]) == INVALID_PARAMS

    def test_responses_are_compact_ascii_lines(self, server: RpcServer) -> None:
        _record_density_votes(server)
        for method in ("rating.summary", "prefs.fit", "generate.candidates"):
            out = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method}))
            assert out is not None and "\n" not in out
            out.encode("ascii")


class TestLogHygiene:
    def test_logs_carry_no_paths_ids_or_log_locations(
        self, server: RpcServer, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        a, b = _docs()[:2]
        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            trial = _pair(server, a, b, blind_seed=0)
            voted = _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1"})
            _ok(server, "rating.summary")
            _ok(server, "prefs.fit")
            _ok(server, "generate.candidates", {"count": 1, "preview": {}})
            _call(server, "rating.vote", {"trial_id": "x", "vote": "1"})
            _call(server, "prefs.fit", {"top": 0})
        assert caplog.records
        text = json.dumps([getattr(r, "rpc", {}) for r in caplog.records]) + " ".join(
            r.getMessage() for r in caplog.records
        )
        for needle in (
            str(tmp_path),
            ".wav",
            ".jsonl",
            trial["trial_id"],
            trial["first"]["path"],
            voted["pattern_a_id"],
        ):
            assert needle not in text
        for record in caplog.records:
            assert record.exc_info is None
            for value in (getattr(record, "rpc", {}) or {}).values():
                assert not (isinstance(value, str) and is_path_like(value))

    def test_results_never_expose_server_paths_except_render_paths(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        _record_density_votes(server)
        results = [
            _ok(server, "rating.summary"),
            _ok(server, "rating.list", {"include_patterns": True}),
            _ok(server, "prefs.fit"),
            _ok(server, "prefs.get"),
            _ok(server, "prefs.reload"),
            _ok(server, "generate.candidates", {"count": 3}),
        ]
        for result in results:
            text = json.dumps(result)
            assert str(tmp_path) not in text
            assert "ratings.jsonl" not in text and "weights.json" not in text


class TestSubprocessNdjson:
    def test_end_to_end_over_stdio(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        ratings = tmp_path / "ratings.jsonl"
        weights = tmp_path / "weights.json"
        proc = _spawn(cache, "--ratings", str(ratings), "--weights", str(weights), "--quiet")
        assert proc.stdin and proc.stdout and proc.stderr

        def send(method: str, params: dict[str, Any] | None = None, id: int = 1) -> dict[str, Any]:
            message: dict[str, Any] = {"jsonrpc": "2.0", "id": id, "method": method}
            if params is not None:
                message["params"] = params
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        listed = send("rating.summary")
        assert listed["result"]["total"] == 0
        votes = ["1", "2", "1", "t"]
        for index, vote in enumerate(votes):
            pair = send("rating.pair", {"seed": 21, "pairs": 4, "index": index, "blind_seed": index})
            trial = pair["result"]
            assert Path(trial["first"]["path"]).is_file()
            assert Path(trial["second"]["path"]).parent == cache.resolve()
            done = send(
                "rating.vote",
                {"trial_id": trial["trial_id"], "vote": vote, "tags": ["great"]},
            )
            assert done["result"]["recorded"] is True
            assert set(done["result"]["revealed"]) == {"1", "2"}
        assert send("rating.vote", {"trial_id": trial["trial_id"], "vote": "1"})["error"][
            "code"
        ] == TRIAL_ALREADY_RATED

        summary = send("rating.summary")["result"]
        assert summary["total"] == 4 and summary["ties"] == 1
        fit = send("prefs.fit", {"top": 2})["result"]
        assert fit["counts"] == {"read": 4, "fitted": 4, "ties": 1, "skipped": 0, "corrupt": 0}
        assert fit["saved"] is True and weights.is_file()
        assert len(fit["top_positive"]) == 2
        candidates = send("generate.candidates", {"seed": 2, "count": 3})["result"]
        assert candidates["ranked"] is True
        assert [c["rank"] for c in candidates["candidates"]] == [1, 2, 3]

        batch = [
            {"jsonrpc": "2.0", "id": "a", "method": "prefs.get"},
            {"jsonrpc": "2.0", "id": "b", "method": "locks.registry"},
            {"jsonrpc": "2.0", "id": "c", "method": "rating.nope"},
        ]
        proc.stdin.write(json.dumps(batch).encode() + b"\n")
        proc.stdin.flush()
        responses = json.loads(proc.stdout.readline())
        assert [r["id"] for r in responses] == ["a", "b", "c"]
        assert responses[0]["result"]["weights"] == fit["weights"]
        assert responses[2]["error"]["code"] == -32601

        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
        assert proc.stdout.read() == b""
        stderr = proc.stderr.read().decode()
        proc.stdout.close()
        proc.stderr.close()
        assert str(tmp_path) not in stderr

        lines = ratings.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 4 and all(json.loads(line)["space"] == "pattern" for line in lines)

    def test_default_paths_come_from_the_working_directory(self, tmp_path: Path) -> None:
        import os
        import sys

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prefs.get"})
        done = subprocess.run(
            [sys.executable, "-m", "ghostbreak.rpc", "--cache-dir", str(tmp_path / "c"), "--quiet"],
            input=request.encode() + b"\n",
            capture_output=True,
            cwd=tmp_path,
            env=env,
            timeout=60,
            check=True,
        )
        assert json.loads(done.stdout)["result"]["available"] is False
        assert not (tmp_path / "data").exists()


class TestSessionParity:
    def test_rpc_votes_fit_like_cli_votes(self, server: RpcServer, tmp_path: Path) -> None:
        """A vote taken over RPC is the same record the CLI path would store."""

        a, b = _docs()[:2]
        trial = _pair(server, a, b, blind_seed=2)
        _ok(server, "rating.vote", {"trial_id": trial["trial_id"], "vote": "1", "tags": ["great"]})
        record = read_pattern_ratings(tmp_path / "ratings.jsonl")[0]
        order = tuple(record["play_order"])
        twin = AuditionPair(
            a, b, vote="1", play_order=order, session_id="rpc", tags=("great",)
        ).to_record()
        twin["timestamp"] = record["timestamp"]
        assert record == {**twin, "tags": ["great"]}
