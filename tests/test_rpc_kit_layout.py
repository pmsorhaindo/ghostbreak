"""ghostbreak-rpc ``kit.layout`` and ``kit.chain_preview`` (#106, F3-F)."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghostbreak.audition.chain_preview import (
    PLAYBACK_SCHEMA,
    chain_hits,
    render_chain_preview,
)
from ghostbreak.audition.pattern_render import synthetic_kit
from ghostbreak.audition.ratings import is_path_like
from ghostbreak.project import kitbanks
from ghostbreak.project.kitlayout import (
    HitSpec,
    KitSpec,
    LayoutComparison,
    LayoutPlan,
    compare_layouts,
    plan_layout,
)
from ghostbreak.rpc import METHODS, RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND
from ghostbreak.samples import chain as chain_module
from ghostbreak.samples.chain import ChainManifest, build_chain
from test_rpc import TestLogHygiene, _call, _error, _request, _spawn

ONE = "one-slot-per-hit"
CHAIN = "chain"


def _kit(name: str = "jungle-a", scale: int = 1) -> dict[str, Any]:
    return KitSpec(
        name=name,
        hits=(
            HitSpec("kick/a.wav", frames=22050 * scale, roles=("kick",)),
            HitSpec("snare/a.wav", frames=18000 * scale, roles=("snare",)),
            HitSpec("hat/a.wav", frames=4000 * scale, roles=("hat",), bits=24),
            HitSpec("perc/a.wav", frames=3000 * scale, channels=1, roles=("perc",)),
        ),
    ).to_json()


def _specs(kits: list[dict[str, Any]]) -> list[KitSpec]:
    return [KitSpec.from_json(kit) for kit in kits]


@pytest.fixture()
def server(tmp_path: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache")


def _result(server: RpcServer, method: str, params: Any) -> Any:
    response = _call(server, _request(method, params))
    assert "error" not in response, response
    return response["result"]


class TestKitLayout:
    def test_method_table(self) -> None:
        assert METHODS["kit.layout"].target is plan_layout
        assert METHODS["kit.chain_preview"].target is render_chain_preview

    def test_default_is_one_slot_per_hit(self, server: RpcServer) -> None:
        kits = [_kit()]
        implicit = _result(server, "kit.layout", {"kits": kits})
        explicit = _result(server, "kit.layout", {"kits": kits, "layout": ONE})
        assert implicit == explicit
        assert implicit["layout"] == ONE
        assert implicit["schema"] == "ghostbreak.kit-layout"
        assert implicit["budget"]["slots_used"] == 4
        assert implicit["budget"]["chain_count"] == 0
        assert implicit["slots"][0]["placements"] == []

    def test_default_layout_constants_stay_one_slot_per_hit(self) -> None:
        assert inspect.signature(plan_layout).parameters["layout"].default == ONE
        assert inspect.signature(kitbanks.write_kit_banks).parameters["layout"].default == ONE

    @pytest.mark.parametrize("layout", [ONE, CHAIN])
    @pytest.mark.parametrize(
        "extra",
        [
            {},
            {"slot_type": "static"},
            {"guard_frames": 64, "max_slices": 2},
            {"flex_ram_budget_mb": 0.05, "flex_ram_margin": 0.0},
            {"guard_frames": 7, "flex_ram_budget_mb": 32},
        ],
    )
    def test_plan_matches_python(
        self, server: RpcServer, layout: str, extra: dict[str, Any]
    ) -> None:
        kits = [_kit("a"), _kit("b", 2)]
        result = _result(server, "kit.layout", {"kits": kits, "layout": layout, **extra})
        direct = plan_layout(_specs(kits), layout=layout, **extra)
        assert result == json.loads(json.dumps(direct.to_json()))
        assert LayoutPlan.from_json(result).plan_id() == direct.plan_id()

    def test_chain_plan_reports_slices_and_budget(self, server: RpcServer) -> None:
        result = _result(
            server, "kit.layout", {"kits": [_kit()], "layout": CHAIN, "guard_frames": 8}
        )
        budget = result["budget"]
        assert budget["layout"] == CHAIN
        assert budget["slots_used"] == budget["chain_count"] == 3
        assert sorted(budget["slices_per_chain"]) == [1, 1, 2]
        assert any(issue["code"] == "chain-unverified" for issue in result["issues"])
        slot = max(result["slots"], key=lambda s: len(s["placements"]))
        assert slot["guard_frames"] == 8
        first, second = slot["placements"]
        assert first["start"] == 0 and second["start"] == first["end"] + 8

    def test_compare(self, server: RpcServer) -> None:
        kits = [_kit("a"), _kit("b")]
        result = _result(
            server, "kit.layout", {"kits": kits, "layout": "compare", "guard_frames": 16}
        )
        direct = compare_layouts(_specs(kits), guard_frames=16)
        assert result == json.loads(json.dumps(direct.to_json()))
        assert result["schema"] == "ghostbreak.kit-layout-comparison"
        assert result["one_slot_per_hit"]["layout"] == ONE
        assert result["chain"]["layout"] == CHAIN
        assert result["slots_saved"] == direct.slots_saved
        assert LayoutComparison.from_json(result).canonical_bytes() == direct.canonical_bytes()

    def test_over_budget_is_a_result_not_an_error(self, server: RpcServer) -> None:
        kits = [_kit(f"k{i}") for i in range(16)]
        result = _result(server, "kit.layout", {"kits": kits, "layout": ONE})
        assert result["budget"]["slots_used"] == 64
        tight = _result(
            server, "kit.layout", {"kits": kits, "flex_ram_budget_mb": 0.01, "flex_ram_margin": 0}
        )
        assert tight["budget"]["fits"] is False
        assert any(i["code"] == "ram-exceeded" for i in tight["issues"])

    def test_deterministic_bytes(self, server: RpcServer) -> None:
        line = _request("kit.layout", {"kits": [_kit()], "layout": CHAIN})
        assert server.handle_line(line) == server.handle_line(line)
        assert server.handle_line(line) == RpcServer().handle_line(line)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"layout": CHAIN},
            {"kits": []},
            {"kits": "x"},
            {"kits": {"name": "a"}},
            {"kits": [None]},
            {"kits": [5]},
            {"kits": [{"name": "a"}]},
            {"kits": [{"name": "a", "hits": []}]},
            {"kits": [{"name": "a", "hits": [], "extra": 1}]},
            {"kits": [_kit()], "layout": "grid"},
            {"kits": [_kit()], "layout": None},
            {"kits": [_kit()], "layout": 3},
            {"kits": [_kit()], "layout": ["chain"]},
            {"kits": [_kit()], "slot_type": "ram"},
            {"kits": [_kit()], "guard_frames": -1},
            {"kits": [_kit()], "guard_frames": 1.5},
            {"kits": [_kit()], "guard_frames": True},
            {"kits": [_kit()], "guard_frames": 10**12, "layout": CHAIN},
            {"kits": [_kit()], "max_slices": 0},
            {"kits": [_kit()], "max_slices": 65},
            {"kits": [_kit()], "flex_ram_budget_mb": "64"},
            {"kits": [_kit()], "flex_ram_budget_mb": True},
            {"kits": [_kit()], "flex_ram_budget_mb": 0},
            {"kits": [_kit()], "flex_ram_margin": 1.5},
            {"kits": [_kit()], "flex_ram_margin": None},
            {"kits": [_kit()], "unknown": 1},
            {"kits": [_kit()] * 17},
            {"kits": [_kit(), {**_kit(), "name": ""}]},
        ],
    )
    def test_invalid_params(self, server: RpcServer, params: Any) -> None:
        response = _call(server, _request("kit.layout", params))
        assert _error(response) == INVALID_PARAMS == -32602
        assert response["id"] == 1
        assert response["error"]["data"]["detail"]

    @pytest.mark.parametrize(
        "mutation",
        [
            {"frames": 0},
            {"frames": "100"},
            {"frames": True},
            {"channels": 3},
            {"bits": 32},
            {"sample_rate": 0},
            {"roles": ["tuba"]},
            {"roles": ["kick", "kick"]},
            {"hit_id": ""},
            {"hit_id": 5},
            {"path": 5},
            {"surprise": 1},
        ],
    )
    def test_invalid_hit_descriptors(
        self, server: RpcServer, mutation: dict[str, Any]
    ) -> None:
        kit = _kit()
        kit["hits"][0] = {**kit["hits"][0], **mutation}
        response = _call(server, _request("kit.layout", {"kits": [kit]}))
        assert _error(response) == INVALID_PARAMS

    def test_missing_hit_field_and_duplicate_ids(self, server: RpcServer) -> None:
        kit = _kit()
        del kit["hits"][0]["frames"]
        assert _error(_call(server, _request("kit.layout", {"kits": [kit]}))) == INVALID_PARAMS
        dup = _kit()
        dup["hits"][1]["hit_id"] = dup["hits"][0]["hit_id"]
        assert _error(_call(server, _request("kit.layout", {"kits": [dup]}))) == INVALID_PARAMS

    @pytest.mark.parametrize(
        "name",
        ["/etc/passwd", "\\\\host\\share", "C:\\x.wav", "c:x.wav", "../up.wav", "a/../../b.wav"],
    )
    @pytest.mark.parametrize("field", ["hit_id", "path"])
    def test_absolute_and_traversal_names_are_rejected(
        self, server: RpcServer, field: str, name: str
    ) -> None:
        kit = _kit()
        kit["hits"][0][field] = name
        response = _call(server, _request("kit.layout", {"kits": [kit]}))
        assert _error(response) == INVALID_PARAMS
        assert "relative name" in response["error"]["data"]["detail"]

    def test_relative_pool_names_are_accepted(self, server: RpcServer) -> None:
        kit = _kit()
        kit["hits"][0]["path"] = "kick/a.wav"
        result = _result(server, "kit.layout", {"kits": [kit]})
        assert result["kits"][0]["hits"][0]["path"] == "kick/a.wav"

    def test_positional_params_are_invalid(self, server: RpcServer) -> None:
        assert _error(_call(server, _request("kit.layout", [[_kit()]]))) == INVALID_PARAMS

    def test_internal_errors_stay_opaque(
        self, server: RpcServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(params: Any, ctx: Any) -> Any:
            raise RuntimeError("/secret/place")

        method = METHODS["kit.layout"]
        monkeypatch.setitem(
            METHODS, "kit.layout", type(method)("kit.layout", plan_layout, boom)
        )
        response = _call(server, _request("kit.layout", {"kits": [_kit()]}))
        assert _error(response) == INTERNAL_ERROR
        assert "secret" not in json.dumps(response)


class TestChainGuard:
    def test_write_kit_banks_chain_stays_guarded(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="plan-only"):
            kitbanks.write_kit_banks(tmp_path, "s", "p", [], tmp_path, seed=1, layout=CHAIN)
        assert list(tmp_path.iterdir()) == []

    def test_rpc_exposes_no_writer(self) -> None:
        assert not any("write" in name or "bank" in name for name in METHODS if name.startswith("kit."))
        assert {
            "pattern.render",
            "generate.bank",
            "locks.registry",
            "kit.layout",
            "kit.chain_preview",
        } <= set(METHODS)

    def test_layout_and_preview_never_reach_writers(
        self, server: RpcServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("writer called")

        for module, name in (
            (kitbanks, "write_kit_banks"),
            (chain_module, "write_chain"),
        ):
            monkeypatch.setattr(module, name, forbidden)
        monkeypatch.chdir(tmp_path)
        _result(server, "kit.layout", {"kits": [_kit()], "layout": "compare"})
        _result(server, "kit.chain_preview", {})
        assert not (tmp_path / "cache").exists() or all(
            p.suffix == ".wav" for p in (tmp_path / "cache").iterdir()
        )


def _read_wav(path: Path) -> tuple[bytes, wave._wave_params]:  # type: ignore[name-defined]
    with wave.open(str(path), "rb") as handle:
        return handle.readframes(handle.getnframes()), handle.getparams()


def _pcm_digest(piece: bytes, bits: int) -> str:
    """The manifest digest: little-endian 16-bit, or sign-extended 32-bit for 24-bit."""

    if bits == 16:
        return hashlib.sha256(piece).hexdigest()
    raw = np.frombuffer(piece, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    value = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    value = np.where(value >= 1 << 23, value - (1 << 24), value)
    return hashlib.sha256(value.astype("<i4").tobytes()).hexdigest()


class TestChainPreview:
    def test_defaults_describe_a_cached_chain(self, server: RpcServer, tmp_path: Path) -> None:
        result = _result(server, "kit.chain_preview", {})
        assert result["schema"] == PLAYBACK_SCHEMA == "ghostbreak.slice-playback"
        assert result["version"] == 1
        assert result["read_only"] is True
        wav = Path(result["path"])
        assert wav == (tmp_path / "cache").resolve() / f"{result['wav_sha256']}.wav"
        data = wav.read_bytes()
        assert hashlib.sha256(data).hexdigest() == result["wav_sha256"]
        assert len(data) == result["wav_bytes"]
        assert [s["hit_id"] for s in result["slices"]] == [
            "kick",
            "snare",
            "closed_hat",
            "rim",
        ]
        assert result["slice_count"] == 4
        assert result["bit_depth"] == 16 and result["sample_rate"] == 44100

    def test_matches_python_build_chain(self, server: RpcServer) -> None:
        params = {
            "kit": {"family": "dark-lofi", "seed": 3, "tracks": {"0": "kick", "2": "shaker"}},
            "bits": 24,
            "guard_frames": 32,
            "zero_cross_window": 16,
        }
        result = _result(server, "kit.chain_preview", params)
        direct = build_chain(
            chain_hits(params["kit"], 24),
            bits=24,
            guard_frames=32,
            zero_cross_window=16,
        )
        manifest = ChainManifest.from_json(result["manifest"])
        assert manifest == direct.manifest
        assert result["manifest_id"] == direct.manifest.manifest_id()
        assert result["wav_sha256"] == hashlib.sha256(direct.wav).hexdigest()
        assert Path(result["path"]).read_bytes() == direct.wav

    def test_slice_offsets_and_durations(self, server: RpcServer) -> None:
        guard = 50
        result = _result(server, "kit.chain_preview", {"guard_frames": guard})
        rate = result["sample_rate"]
        slices = result["slices"]
        manifest = result["manifest"]["slices"]
        assert slices[0]["start_frame"] == 0
        assert slices[-1]["end_frame"] == result["total_frames"]
        assert result["duration_s"] == result["total_frames"] / rate
        for position, entry in enumerate(slices):
            assert entry["index"] == position
            assert entry["start_frame"] == manifest[position]["start"]
            assert entry["end_frame"] == manifest[position]["end"]
            assert entry["frames"] == entry["end_frame"] - entry["start_frame"] > 0
            assert entry["start_s"] == entry["start_frame"] / rate
            assert entry["duration_s"] == entry["frames"] / rate
            assert entry["role"] == entry["hit_id"]
            assert entry["loop_frame"] is None
            if position:
                assert entry["start_frame"] == slices[position - 1]["end_frame"] + guard

    @pytest.mark.parametrize("bits", [16, 24])
    def test_slice_frames_play_back_the_hit_audio(self, server: RpcServer, bits: int) -> None:
        result = _result(
            server, "kit.chain_preview", {"bits": bits, "guard_frames": 20, "kit": {"seed": 2}}
        )
        raw, params = _read_wav(Path(result["path"]))
        assert params.nframes == result["total_frames"]
        assert params.framerate == result["sample_rate"]
        assert params.sampwidth == bits // 8
        assert params.nchannels == result["channels"]
        frame_bytes = params.sampwidth * params.nchannels
        for entry, source in zip(result["slices"], result["manifest"]["slices"], strict=True):
            piece = raw[entry["start_frame"] * frame_bytes : entry["end_frame"] * frame_bytes]
            assert len(piece) == entry["frames"] * frame_bytes
            assert _pcm_digest(piece, bits) == source["source"]["pcm_sha256"]
        gap = raw[
            result["slices"][0]["end_frame"] * frame_bytes : result["slices"][1]["start_frame"]
            * frame_bytes
        ]
        assert gap == bytes(20 * frame_bytes)

    def test_distinct_roles_only(self, server: RpcServer) -> None:
        kit = {"tracks": {"0": "kick", "1": "kick", "2": "snare", "5": "snare", "7": "clap"}}
        result = _result(server, "kit.chain_preview", {"kit": kit})
        assert [s["hit_id"] for s in result["slices"]] == ["kick", "snare", "clap"]

    def test_cache_is_content_addressed_and_deterministic(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        first = _result(server, "kit.chain_preview", {"guard_frames": 4})
        wav = Path(first["path"])
        mtime = wav.stat().st_mtime_ns
        assert _result(server, "kit.chain_preview", {"guard_frames": 4}) == first
        assert wav.stat().st_mtime_ns == mtime
        wav.write_bytes(b"corrupt")
        assert _result(server, "kit.chain_preview", {"guard_frames": 4}) == first
        assert hashlib.sha256(wav.read_bytes()).hexdigest() == first["wav_sha256"]
        other = _result(server, "kit.chain_preview", {"guard_frames": 5})
        assert other["path"] != first["path"]
        assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == sorted(
            [Path(first["path"]).name, Path(other["path"]).name]
        )

    def test_read_only_wrt_octatrack_files(self, server: RpcServer, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        sentinel = project / "markers.work"
        sentinel.write_bytes(b"untouched")
        _result(server, "kit.chain_preview", {})
        _result(server, "kit.layout", {"kits": [_kit()], "layout": "compare"})
        written = sorted(p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*") if p.is_file())
        assert written == ["cache", "project"]
        assert [p.suffix for p in (tmp_path / "cache").iterdir()] == [".wav"]
        assert [p.name for p in project.iterdir()] == ["markers.work"]
        assert sentinel.read_bytes() == b"untouched"

    def test_layout_alone_writes_nothing(self, server: RpcServer, tmp_path: Path) -> None:
        _result(server, "kit.layout", {"kits": [_kit()], "layout": CHAIN})
        assert not (tmp_path / "cache").exists()
        assert list(tmp_path.iterdir()) == []

    def test_planned_chain_matches_preview_offsets(self, server: RpcServer) -> None:
        preview = _result(server, "kit.chain_preview", {"guard_frames": 12})
        kit = KitSpec(
            name="synthetic",
            hits=tuple(
                HitSpec(entry["hit_id"], frames=entry["frames"], channels=1, bits=16)
                for entry in preview["slices"]
            ),
        ).to_json()
        plan = _result(
            server, "kit.layout", {"kits": [kit], "layout": CHAIN, "guard_frames": 12}
        )
        assert len(plan["slots"]) == 1
        placements = plan["slots"][0]["placements"]
        assert [(p["hit_id"], p["start"], p["end"]) for p in placements] == [
            (s["hit_id"], s["start_frame"], s["end_frame"]) for s in preview["slices"]
        ]
        assert plan["slots"][0]["wav_bytes"] == preview["wav_bytes"]

    @pytest.mark.parametrize(
        "params",
        [
            {"bits": 8},
            {"bits": 32},
            {"bits": "16"},
            {"bits": True},
            {"bits": 16.0},
            {"guard_frames": -1},
            {"guard_frames": 1.5},
            {"guard_frames": "1"},
            {"guard_frames": True},
            {"guard_frames": 441001},
            {"zero_cross_window": -1},
            {"zero_cross_window": 44101},
            {"zero_cross_window": None},
            {"kit": {"kind": "files"}},
            {"kit": {"family": "nope"}},
            {"kit": {"seed": -1}},
            {"kit": {"tracks": {"x": "kick"}}},
            {"kit": {"tracks": {"0": "tuba"}}},
            {"kit": {"tracks": {}}},
            {"kit": {"unknown": 1}},
            {"kit": 5},
            {"kit": "/etc/passwd"},
            {"path": "/tmp/out.wav"},
            {"unknown": 1},
        ],
    )
    def test_invalid_params(self, server: RpcServer, params: Any) -> None:
        response = _call(server, _request("kit.chain_preview", params))
        assert _error(response) == INVALID_PARAMS
        assert response["error"]["data"]["detail"]

    def test_invalid_input_writes_nothing(self, server: RpcServer, tmp_path: Path) -> None:
        _call(server, _request("kit.chain_preview", {"bits": 8}))
        _call(server, _request("kit.chain_preview", {"kit": {"family": "nope"}}))
        assert not (tmp_path / "cache").exists()

    def test_null_kit_uses_default(self, server: RpcServer) -> None:
        assert _result(server, "kit.chain_preview", {"kit": None}) == _result(
            server, "kit.chain_preview", {}
        )

    def test_python_api_defaults_to_studio_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GHOSTBREAK_STUDIO_CACHE", raising=False)
        preview = render_chain_preview()
        assert preview.path.parent == (tmp_path / "data" / "private" / "studio-cache").resolve()
        assert len(synthetic_kit(None)) == len(chain_hits())

    def test_cache_dir_from_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GHOSTBREAK_STUDIO_CACHE", str(tmp_path / "env-cache"))
        result = _call(RpcServer(), _request("kit.chain_preview"))["result"]
        assert Path(result["path"]).parent == (tmp_path / "env-cache").resolve()


class TestKitLogHygiene:
    HOSTILE = [
        _request("kit.layout", {"kits": [{"name": "/opt/me/kit", "hits": []}]}, id="/tmp/x"),
        _request("kit.layout", {"kits": [_kit("/srv/private")], "layout": "/etc/passwd"}, id=1),
        _request("kit.layout", {"kits": [{**_kit(), "name": "C:\\Users\\me"}]}, id=2),
        _request("kit.layout", {"/tmp/key": 1, "kits": [_kit()]}, id=3),
        _request("kit.chain_preview", {"kit": {"family": "/x/y"}}, id=4),
        _request("kit.chain_preview", {"/tmp/key": 1}, id=5),
        _request("kit.layout", {"kits": [{"name": "a", "hits": [{"hit_id": "/abs/hit.wav"}]}]}),
    ]

    def _good(self) -> list[str]:
        kit = _kit()
        kit["hits"][0]["path"] = "kick/secret-sample.wav"
        return [
            _request("kit.layout", {"kits": [kit], "layout": CHAIN}, id=90),
            _request("kit.layout", {"kits": [kit], "layout": "compare"}, id=91),
            _request("kit.chain_preview", {}, id=92),
        ]

    def test_no_path_like_value_in_any_record(
        self, server: RpcServer, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            responses = [_call(server, line) for line in [*self.HOSTILE, *self._good()]]
        assert caplog.records
        wav_path = responses[-1]["result"]["path"]
        for record in caplog.records:
            strings: list[str] = [record.getMessage()]
            TestLogHygiene()._walk(getattr(record, "rpc", {}), strings)
            for text in strings:
                assert not is_path_like(text), text
                assert wav_path not in text
                assert str(tmp_path) not in text
                assert ".wav" not in text
                assert "secret-sample" not in text
            assert record.exc_info is None

    def test_formatted_stderr_is_path_free(self, tmp_path: Path) -> None:
        stream = io.StringIO()
        rpc_server.configure_logging(stream)
        try:
            server = RpcServer(cache_dir=tmp_path / "cache")
            responses = [_call(server, line) for line in [*self.HOSTILE, *self._good()]]
        finally:
            rpc_server._log.handlers.clear()
            rpc_server._log.propagate = True
        text = stream.getvalue()
        assert text
        for raw in text.splitlines():
            strings: list[str] = []
            TestLogHygiene()._walk(json.loads(raw), strings)
            assert not any(is_path_like(s) for s in strings), raw
        assert responses[-1]["result"]["path"] not in text
        assert "secret-sample" not in text
        assert str(tmp_path) not in text
        assert "Traceback" not in text
        events = [json.loads(line) for line in text.splitlines()]
        methods = {e.get("method") for e in events}
        assert {"kit.layout", "kit.chain_preview"} <= methods

    def test_failed_layout_logs_code_only(
        self, server: RpcServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            _call(server, _request("kit.layout", {"kits": [{"name": "/private/kit", "hits": []}]}))
        failed = [r for r in caplog.records if r.getMessage() == "request failed"]
        assert len(failed) == 1
        fields = failed[0].rpc  # type: ignore[attr-defined]
        assert fields["code"] == INVALID_PARAMS
        assert fields["method"] == "kit.layout"
        assert "private" not in json.dumps(fields)


class TestNdjson:
    def test_serve_round_trip(self, tmp_path: Path) -> None:
        server = RpcServer(cache_dir=tmp_path / "cache")
        lines = [
            _request("kit.layout", {"kits": [_kit()]}, id=1),
            _request("kit.layout", {"kits": [_kit()], "layout": CHAIN}, id=2),
            _request("kit.layout", {"kits": [_kit()], "layout": "compare"}, id=3),
            _request("kit.chain_preview", {"guard_frames": 3}, id=4),
            _request("kit.layout", {"kits": [_kit()], "layout": "grid"}, id=5),
            _request("kit.nope", {}, id=6),
            _request("kit.layout", {"kits": [_kit()]}, id=...),
        ]
        stdin = io.BytesIO(("\n".join(lines) + "\n").encode())
        stdout = io.StringIO()
        assert server.serve(stdin, stdout) == 0
        out = stdout.getvalue().splitlines()
        assert len(out) == 6
        parsed = [json.loads(line) for line in out]
        assert [p["id"] for p in parsed] == [1, 2, 3, 4, 5, 6]
        assert parsed[0]["result"]["layout"] == ONE
        assert parsed[1]["result"]["layout"] == CHAIN
        assert parsed[2]["result"]["schema"] == "ghostbreak.kit-layout-comparison"
        assert parsed[3]["result"]["schema"] == PLAYBACK_SCHEMA
        assert _error(parsed[4]) == INVALID_PARAMS
        assert _error(parsed[5]) == METHOD_NOT_FOUND
        for line in out:
            assert "\n" not in line
            line.encode("ascii")
            assert json.dumps(json.loads(line), sort_keys=True, separators=(",", ":")) == line

    def test_batch_mixes_new_and_old_methods(self, server: RpcServer) -> None:
        batch = [
            json.loads(_request("locks.registry", id=1)),
            json.loads(_request("kit.layout", {"kits": [_kit()]}, id=2)),
            json.loads(_request("kit.chain_preview", {"bits": 9}, id=3)),
            json.loads(_request("kit.chain_preview", {}, id=...)),
        ]
        responses = json.loads(server.handle_line(json.dumps(batch)))
        assert [r["id"] for r in responses] == [1, 2, 3]
        assert "result" in responses[1]
        assert _error(responses[2]) == INVALID_PARAMS

    def test_subprocess_session(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        proc = _spawn(cache)
        assert proc.stdin and proc.stdout and proc.stderr

        def send(line: str) -> Any:
            proc.stdin.write(line.encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        plan = send(_request("kit.layout", {"kits": [_kit()], "layout": CHAIN}, id=1))
        assert LayoutPlan.from_json(plan["result"]).budget.slots_used == 3
        preview = send(_request("kit.chain_preview", {"guard_frames": 6}, id=2))
        wav = Path(preview["result"]["path"])
        assert wav.parent == cache.resolve() and wav.is_file()
        assert _error(send(_request("kit.layout", {"kits": [_kit()], "layout": 7}, id=3))) == (
            INVALID_PARAMS
        )
        assert _error(send("{bad")) == -32700
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
        assert proc.stdout.read() == b""
        stderr = proc.stderr.read().decode()
        proc.stdout.close()
        proc.stderr.close()
        assert stderr
        for raw in stderr.splitlines():
            strings: list[str] = []
            TestLogHygiene()._walk(json.loads(raw), strings)
            assert not any(is_path_like(s) for s in strings), raw
        assert str(wav) not in stderr and str(tmp_path) not in stderr
        ready = json.loads(stderr.splitlines()[0])
        assert {"kit.layout", "kit.chain_preview"} <= set(ready["methods"])
        assert sorted(p.name for p in cache.iterdir()) == [wav.name]
