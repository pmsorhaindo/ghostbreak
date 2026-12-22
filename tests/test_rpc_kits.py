"""``kits.*`` RPC methods: sources, stored kits, evaluation and learning (#147, #148)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ghostbreak.audition.ratings import is_path_like
from ghostbreak.kits.manifest import CORE_ROLES
from ghostbreak.project import bank, kitbanks, samplelocks
from ghostbreak.rpc import METHODS, RpcServer
from ghostbreak.rpc.errors import INVALID_PARAMS, KIT_NOT_FOUND, STORE_ERROR
from ghostbreak.samples import sources
from ghostbreak.samples.sources import SampleSource
from kit_library import snapshot, write_library
from test_rpc import ROOT, _call, _request, _subprocess_env

KIT_METHODS = {name for name in METHODS if name.startswith("kits.")}


@pytest.fixture(autouse=True)
def no_real_libraries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Suggestions must not look at the machine running the tests."""

    found = [SampleSource(tmp_path / "library", "Library"), SampleSource(tmp_path / "b", "B")]
    monkeypatch.setattr(sources, "discover_sources", lambda: found)


@pytest.fixture()
def server(tmp_path: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache", app_data=tmp_path / "app")


@pytest.fixture()
def library(server: RpcServer, tmp_path: Path) -> Path:
    root = write_library(tmp_path / "library", 3)
    _ok(server, "kits.sources.set", {"roots": [{"path": str(root), "label": "Library"}]})
    _ok(server, "kits.sources.scan")
    return root


def _ok(server: RpcServer, method: str, params: Any = None) -> Any:
    response = _call(server, _request(method, params))
    assert "error" not in response, response
    return response["result"]


def _error(server: RpcServer, method: str, params: Any = None) -> dict[str, Any]:
    response = _call(server, _request(method, params))
    assert "result" not in response, response
    return response["error"]


def _generate(server: RpcServer, **params: Any) -> dict[str, Any]:
    return _ok(server, "kits.generate", {"genre": "dnb", "subgenre": "liquid", **params})["kits"][0]


def test_method_names() -> None:
    assert KIT_METHODS == {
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
    assert all(callable(METHODS[name].target) for name in KIT_METHODS)


def test_genres(server: RpcServer) -> None:
    genres = _ok(server, "kits.genres")["genres"]
    assert [genre["genre"] for genre in genres] == ["dnb", "jungle", "techno", "house"]
    assert sum(len(genre["subgenres"]) for genre in genres) == 21


class TestSources:
    def test_set_list_scan(self, server: RpcServer, tmp_path: Path) -> None:
        listed = _ok(server, "kits.sources.list")
        assert listed["roots"] == []
        assert [root["label"] for root in listed["suggested"]] == ["Library", "B"]
        assert not (tmp_path / "app").exists()

        root = write_library(tmp_path / "library", 2)
        before = snapshot(root)
        result = _ok(server, "kits.sources.set", {"roots": [str(root)]})
        assert result["roots"] == [
            {
                "id": SampleSource(root, "library").id,
                "path": str(root),
                "label": "library",
                "enabled": True,
                "available": True,
            }
        ]
        assert [item["label"] for item in result["suggested"]] == ["B"]
        assert _ok(server, "kits.sources.list") == result

        first = _ok(server, "kits.sources.scan", {"limit": 10})
        assert (first["measured"], first["remaining"], first["complete"]) == (10, 14, False)
        second = _ok(server, "kits.sources.scan")
        assert (second["measured"], second["reused"], second["complete"]) == (14, 10, True)
        assert set(second["one_shots"]) == set(CORE_ROLES)
        assert "rows" not in second
        assert snapshot(root) == before

    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("kits.sources.list", {"x": 1}),
            ("kits.sources.set", {}),
            ("kits.sources.set", {"roots": "/a"}),
            ("kits.sources.set", {"roots": ["relative"]}),
            ("kits.sources.set", {"roots": ["/"]}),
            ("kits.sources.set", {"roots": [{"path": "/a", "enabled": "yes"}]}),
            ("kits.sources.scan", {}),  # nothing configured
            ("kits.sources.scan", {"limit": 0}),
            ("kits.sources.scan", {"limit": 1.5}),
        ],
    )
    def test_invalid(self, server: RpcServer, method: str, params: Any) -> None:
        assert _error(server, method, params)["code"] == INVALID_PARAMS


class TestKits:
    def test_lifecycle(self, server: RpcServer, library: Path, tmp_path: Path) -> None:
        before = snapshot(library)
        made = _generate(server, seed=5, name="First")
        assert (made["name"], made["genre"], made["subgenre"]) == ("First", "dnb", "liquid")
        assert made["existing"] is False and made["pad_leading"] is False
        assert Path(made["folder"]) == tmp_path / "app" / "kits" / made["kit_id"]
        for role, sample in made["samples"].items():
            assert Path(sample["path"]).is_file()
            assert Path(sample["path"]) == Path(made["folder"]) / sample["relative_path"]
            assert "descriptors" not in sample
            assert role in made["evaluation"]["roles"]
        assert _generate(server, seed=5)["existing"] is True

        other = _ok(server, "kits.generate", {"genre": "house", "count": 2})
        assert other["requested"] == 2 and other["count"] == len(other["kits"])
        listed = _ok(server, "kits.list")
        assert listed["total"] == 1 + other["count"]
        only = _ok(server, "kits.list", {"genre": "dnb"})
        assert [kit["kit_id"] for kit in only["kits"]] == [made["kit_id"]]
        assert _ok(server, "kits.list", {"genre": "dnb", "subgenre": "roller"})["total"] == 0
        assert len(_ok(server, "kits.list", {"limit": 1, "offset": 1})["kits"]) == 1

        library.rename(tmp_path / "unplugged")
        got = _ok(server, "kits.get", {"kit_id": made["kit_id"]})
        assert got["damaged_roles"] == []
        assert {k: v for k, v in made.items() if k != "existing"} == {
            k: v for k, v in got.items() if k != "damaged_roles"
        }
        assert _ok(server, "kits.delete", {"kit_id": made["kit_id"]})["deleted"] is True
        assert not Path(made["folder"]).exists()
        error = _error(server, "kits.get", {"kit_id": made["kit_id"]})
        assert error["code"] == KIT_NOT_FOUND
        assert snapshot(tmp_path / "unplugged") == before

    def test_evaluate(self, server: RpcServer, library: Path) -> None:
        made = _generate(server)
        own = _ok(server, "kits.evaluate", {"kit_id": made["kit_id"]})
        assert own["evaluation"] == made["evaluation"]
        assert own["preference"] is None
        assert {entry["genre"] for entry in own["comparison"]} == {"dnb"}
        assert len(own["comparison"]) == 7
        cross = _ok(
            server,
            "kits.evaluate",
            {"kit_id": made["kit_id"], "genre": "techno", "subgenre": "peak_time", "compare": "all"},
        )
        assert cross["evaluation"]["subgenre"] == "peak_time"
        assert len(cross["comparison"]) == 25
        scores = {(e["genre"], e["subgenre"]): e["score"] for e in cross["comparison"]}
        assert scores["dnb", "liquid"] == own["evaluation"]["score"]
        plain = _ok(server, "kits.evaluate", {"kit_id": made["kit_id"], "compare": "none"})
        assert "comparison" not in plain
        parent = _ok(server, "kits.evaluate", {"kit_id": made["kit_id"], "subgenre": None})
        assert parent["evaluation"]["subgenre"] is None

    def test_rate_and_learn(self, server: RpcServer, library: Path) -> None:
        empty = _ok(server, "kits.learn")
        assert empty == {"updated": [], "ratings_total": 0, "corrupt_count": 0, "progress": {}}
        a = _generate(server, seed=0)
        # Preferences are learned from the core roles, so b must differ there.
        b = next(
            kit
            for kit in (_generate(server, seed=seed) for seed in range(1, 20))
            if all(kit["samples"][r]["sha256"] != a["samples"][r]["sha256"] for r in ("kick", "hat"))
        )
        rated = _ok(
            server,
            "kits.rate",
            {"kit_id": a["kit_id"], "stars": 5, "context": {"pattern_seed": 7, "tempo": 174}},
        )
        assert (rated["genre"], rated["subgenre"], rated["stars"]) == ("dnb", "liquid", 5)
        _ok(server, "kits.rate", {"kit_id": b["kit_id"], "thumbs": "down"})
        voted = _ok(
            server,
            "kits.rate",
            {"kit_id": a["kit_id"], "against": b["kit_id"], "outcome": "this"},
        )
        assert (voted["against"], voted["outcome"]) == (b["kit_id"], "this")
        ratings = {kit["kit_id"]: kit["rating"] for kit in _ok(server, "kits.list")["kits"]}
        assert ratings[a["kit_id"]]["stars"] == 5
        assert ratings[b["kit_id"]]["thumbs"] == "down"

        learned = _ok(server, "kits.learn", {"genre": "dnb"})
        assert [item["genre"] for item in learned["updated"]] == ["dnb"]
        assert learned["ratings_total"] == 3
        assert learned["progress"]["dnb"][0]["mean_stars"] == 3.5
        assert _ok(server, "kits.learn", {"genre": "house"})["updated"] == []

        chance = {
            kit["kit_id"]: _ok(server, "kits.evaluate", {"kit_id": kit["kit_id"]})["preference"][
                "probability"
            ]
            for kit in (a, b)
        }
        assert chance[a["kit_id"]] > chance[b["kit_id"]]
        later = _generate(server, seed=300)
        assert later["revision"] == 1
        assert later["scores"]["preference"] != 0

    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("kits.generate", {}),
            ("kits.generate", {"genre": "trance"}),
            ("kits.generate", {"genre": "dnb", "subgenre": "deep"}),
            ("kits.generate", {"genre": "dnb", "seed": "1"}),
            ("kits.generate", {"genre": "dnb", "count": 9}),
            ("kits.generate", {"genre": "dnb", "tempo": 0}),
            ("kits.generate", {"genre": "dnb", "output": "/tmp"}),
            ("kits.generate", {"genre": "dnb"}),  # nothing scanned
            ("kits.list", {"subgenre": "liquid"}),
            ("kits.list", {"limit": 0}),
            ("kits.get", {}),
            ("kits.get", {"kit_id": "../../etc"}),
            ("kits.delete", {"kit_id": ".."}),
            ("kits.delete", {"kit_id": 5}),
            ("kits.evaluate", {"kit_id": "x", "compare": "some"}),
            ("kits.rate", {"stars": 5}),
            ("kits.learn", {"genre": "polka"}),
        ],
    )
    def test_invalid(self, server: RpcServer, method: str, params: Any) -> None:
        error = _error(server, method, params)
        assert error["code"] == INVALID_PARAMS
        assert error["data"]["detail"]

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"stars": 6},
            {"stars": True},
            {"stars": 4, "thumbs": "up"},
            {"outcome": "this"},
            {"stars": 4, "context": {"notes": "x"}},
            {"stars": 4, "genre": "house", "subgenre": "liquid"},
        ],
    )
    def test_invalid_ratings(self, server: RpcServer, library: Path, params: Any) -> None:
        made = _generate(server)
        error = _error(server, "kits.rate", {"kit_id": made["kit_id"], **params})
        assert error["code"] == INVALID_PARAMS
        unknown = {"kit_id": made["kit_id"], "against": "0" * 64, "outcome": "this"}
        assert _error(server, "kits.rate", unknown)["code"] == KIT_NOT_FOUND

    def test_store_errors_hide_paths(
        self, server: RpcServer, library: Path, tmp_path: Path
    ) -> None:
        for path in library.rglob("kick_*.wav"):
            path.unlink()
        error = _error(server, "kits.generate", {"genre": "dnb"})
        assert error["code"] == STORE_ERROR and "scan again" in error["data"]["detail"]
        blocked = RpcServer(app_data=tmp_path / "file")
        (tmp_path / "file").write_text("not a folder")
        error = _error(blocked, "kits.sources.set", {"roots": [str(library)]})
        assert error["code"] == STORE_ERROR
        assert str(tmp_path) not in json.dumps(error)


def test_writes_only_kit_files_in_app_data(
    server: RpcServer,
    library: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every method runs with the project writers disabled and nothing else is written."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a project writer was called")

    for module in (bank, kitbanks, samplelocks):
        for name in dir(module):
            if name.startswith("write_"):
                monkeypatch.setattr(module, name, forbidden)
    before = snapshot(library)
    with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
        a, b = _generate(server, seed=1), _generate(server, seed=2)
        calls = {
            "kits.genres": {},
            "kits.sources.list": {},
            "kits.sources.set": {"roots": [str(library)]},
            "kits.sources.scan": {},
            "kits.generate": {"genre": "house"},
            "kits.list": {},
            "kits.get": {"kit_id": a["kit_id"]},
            "kits.evaluate": {"kit_id": a["kit_id"], "compare": "all"},
            "kits.rate": {"kit_id": a["kit_id"], "stars": 4},
            "kits.learn": {},
            "kits.delete": {"kit_id": b["kit_id"]},
        }
        assert set(calls) == KIT_METHODS
        for method, params in calls.items():
            _ok(server, method, params)
    assert snapshot(library) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["app", "library"]
    names = {path.name for path in (tmp_path / "app").rglob("*") if path.is_file()}
    assert names <= {
        "sample-sources.json",
        "sample-features.json",
        "feature-calibration.json",
        "ratings.jsonl",
        "weights-dnb.json",
        "kit.json",
        *(f"{role}.wav" for role in {**a["samples"], **b["samples"]}),
    }
    assert names >= {"kit.json", "ratings.jsonl", "weights-dnb.json"}
    for record in caplog.records:
        logged = [record.getMessage(), *map(str, getattr(record, "rpc", {}).values())]
        assert not any(is_path_like(text) or str(tmp_path) in text for text in logged)


def test_app_data_option_and_environment(tmp_path: Path) -> None:
    root = write_library(tmp_path / "library", 1)
    line = _request("kits.sources.set", {"roots": [str(root)]}).encode() + b"\n"
    env = _subprocess_env()
    for args, extra, folder in (
        (["--app-data", str(tmp_path / "flag")], {}, "flag"),
        ([], {"GHOSTBREAK_APP_DATA": str(tmp_path / "env")}, "env"),
    ):
        done = subprocess.run(
            [sys.executable, "-m", "ghostbreak.rpc", *args],
            input=line,
            capture_output=True,
            env={**env, "HOME": str(tmp_path / "home"), **extra},
            cwd=ROOT,
            timeout=60,
            check=True,
        )
        assert json.loads(done.stdout)["result"]["roots"][0]["available"] is True
        assert (tmp_path / folder / "sample-sources.json").is_file()
        assert str(tmp_path) not in done.stderr.decode()
