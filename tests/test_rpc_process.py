"""ghostbreak-rpc ``process.preview`` and ``process.commit`` (#105 F5-H)."""

from __future__ import annotations

import hashlib
import json
import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghostbreak.audition.ratings import is_path_like
from ghostbreak.project import kitbanks
from ghostbreak.rpc import METHODS, RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import INVALID_PARAMS
from ghostbreak.samples import chain as chain_module
from ghostbreak.samples.audio import encode_wav
from ghostbreak.samples.convert import quantize_pcm
from ghostbreak.samples.process import DspProcessingRecord, ProcessingRecord
from ghostbreak.samples.recipe import HighpassOp, PadLeadingOp, Recipe
from ghostbreak.samples.recipe_preview import (
    COMMIT_SCHEMA,
    PREVIEW_SCHEMA,
    commit_recipe,
    preview_recipe,
)
from ghostbreak.samples.synth import render_voice
from test_rpc import _call, _request, _spawn

NEW_METHODS = {"process.preview", "process.commit"}
LEGACY_METHODS = {
    "pattern.render",
    "generate.bank",
    "locks.registry",
    "export.project",
    "preflight.run",
    "kit.layout",
    "kit.chain_preview",
    "rating.pair",
    "rating.vote",
    "rating.list",
    "rating.summary",
    "prefs.fit",
    "prefs.get",
    "prefs.reload",
    "generate.candidates",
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
    "patterns.generate_family",
    "patterns.list",
    "patterns.get",
    "patterns.delete",
    "patterns.audition",
    "combo.rate",
    "combo.ratings",
    "banks.preview_plan",
    "banks.build",
    "reference.analyze",
    "groove.list",
    "groove.get",
    "groove.save",
    "groove.delete",
    "groove.apply",
    "groove.match_kits",
}

HPF = {
    "schema": "ghostbreak.recipe",
    "version": 1,
    "ops": [{"op": "hpf", "cutoff_hz": 120.0, "order": 2}],
}
EMPTY = {"schema": "ghostbreak.recipe", "version": 1, "ops": []}
FOLD = {
    "schema": "ghostbreak.recipe",
    "version": 1,
    "ops": [{"op": "fold_mono"}],
}
PAD = {
    "schema": "ghostbreak.recipe",
    "version": 1,
    "ops": [{"op": "pad_leading", "frames": 441}],
}


@pytest.fixture()
def server(tmp_path: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache")


def _ok(server: RpcServer, method: str, params: Any = None) -> dict[str, Any]:
    response = _call(server, _request(method, params))
    assert "error" not in response, response
    return response["result"]


def _err(server: RpcServer, method: str, params: Any = None) -> dict[str, Any]:
    response = _call(server, _request(method, params))
    assert "result" not in response, response
    return response["error"]


def _pool(tmp_path: Path, name: str = "AUDIO") -> Path:
    pool = tmp_path / "set" / name
    pool.mkdir(parents=True)
    return pool


def _write_kick(path: Path, seed: int = 0) -> Path:
    samples = render_voice("kick", seed, "bright-clean")
    pcm = quantize_pcm(samples, 24, dither=False, rng=np.random.default_rng(0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav(pcm, 44100, 24))
    return path


def _write_inverted_stereo(path: Path) -> Path:
    """A 24-bit stereo WAV whose right channel is exactly ``-left``."""

    left = render_voice("kick", 0, "bright-clean")[:, :1]
    pcm = quantize_pcm(left, 24, dither=False, rng=np.random.default_rng(0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav(np.hstack((pcm, -pcm)), 44100, 24))
    return path


def _wav_meta(path: str | Path) -> tuple[int, int, int]:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes(), handle.getnchannels(), handle.getsampwidth()


class TestMethodTable:
    def test_new_methods_registered_and_legacy_kept(self) -> None:
        assert NEW_METHODS <= set(METHODS)
        assert LEGACY_METHODS <= set(METHODS)
        assert NEW_METHODS | LEGACY_METHODS == set(METHODS)

    def test_targets_are_public_python_functions(self) -> None:
        assert METHODS["process.preview"].target is preview_recipe
        assert METHODS["process.commit"].target is commit_recipe

    def test_no_binary_writer_is_reachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("writer called")

        monkeypatch.setattr(kitbanks, "write_kit_banks", forbidden)
        monkeypatch.setattr(chain_module, "write_chain", forbidden)
        assert not any(
            word in name for name in NEW_METHODS for word in ("write", "bank", "marker", "lock")
        )


class TestProcessPreview:
    def test_synthetic_default_recipe_is_cached(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        result = _ok(server, "process.preview", {"source": {"kind": "synthetic"}})
        assert result["schema"] == PREVIEW_SCHEMA
        assert result["read_only"] is True
        assert result["pad_leading"] is False
        assert result["recipe_name"] == "default"
        assert result["recipe"] == EMPTY
        path = Path(result["path"])
        assert path == (tmp_path / "cache").resolve() / f"{result['sha256']}.wav"
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == result["sha256"]
        frames, channels, width = _wav_meta(path)
        assert frames == result["frames"] == result["after"]["frames"]
        assert channels == result["channels"]
        assert width == 3
        assert result["before"]["frames"] == result["after"]["frames"]
        record = ProcessingRecord.from_dict(result["processing"])
        assert type(record) is ProcessingRecord
        assert record.source_name == "kick.wav"
        assert record.recipe_fingerprint is None

    def test_same_params_same_sha256(self, server: RpcServer, tmp_path: Path) -> None:
        params = {
            "source": {"kind": "synthetic", "role": "snare", "seed": 2},
            "recipe": HPF,
        }
        first = _ok(server, "process.preview", params)
        other = RpcServer(cache_dir=tmp_path / "other")
        second = _ok(other, "process.preview", params)
        assert first["sha256"] == second["sha256"]
        assert first["recipe_fingerprint"] == second["recipe_fingerprint"]
        assert first["path"] != second["path"]
        assert Path(first["path"]).read_bytes() == Path(second["path"]).read_bytes()

    def test_hpf_changes_audio_and_records_provenance(self, server: RpcServer) -> None:
        plain = _ok(server, "process.preview", {"source": {"role": "closed_hat", "seed": 1}})
        filtered = _ok(
            server,
            "process.preview",
            {"source": {"role": "closed_hat", "seed": 1}, "recipe": HPF},
        )
        assert plain["sha256"] != filtered["sha256"]
        assert filtered["pad_leading"] is False
        assert filtered["recipe_name"] == Recipe((HighpassOp(cutoff_hz=120),)).name
        record = ProcessingRecord.from_dict(filtered["processing"])
        assert isinstance(record, DspProcessingRecord)
        assert record.hpf is True
        assert record.recipe_fingerprint == filtered["recipe_fingerprint"]
        assert Recipe.from_record(record) == Recipe.from_dict(HPF)

    def test_path_source_does_not_mutate_file(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        source = _write_kick(tmp_path / "sources" / "kick.wav")
        before = source.read_bytes()
        result = _ok(
            server,
            "process.preview",
            {"source": str(source), "recipe": HPF},
        )
        assert source.read_bytes() == before
        assert result["source"]["kind"] == "path"
        assert result["source"]["name"] == "kick.wav"
        assert Path(result["path"]).is_file()
        assert result["path"] != str(source.resolve())

    def test_before_after_metrics_for_pad(self, server: RpcServer) -> None:
        result = _ok(
            server,
            "process.preview",
            {"source": {"role": "rim", "seed": 4}, "recipe": PAD},
        )
        assert result["pad_leading"] is True
        assert result["after"]["frames"] == result["before"]["frames"] + 441
        assert result["duration_s"] == pytest.approx(result["after"]["duration_s"])
        assert result["processing"]["pad_leading"] is True
        assert result["processing"]["pad_leading_frames"] == 441

    def test_pad_leading_off_by_default(self, server: RpcServer) -> None:
        omitted = _ok(server, "process.preview", {"source": {"seed": 0}})
        empty = _ok(server, "process.preview", {"source": {"seed": 0}, "recipe": EMPTY})
        flags = Recipe.from_flags(trim_tail=True, fold_mono=True).to_dict()
        flagged = _ok(
            server, "process.preview", {"source": {"seed": 0}, "recipe": flags}
        )
        for result in (omitted, empty, flagged):
            assert result["pad_leading"] is False
            assert all(op["op"] != "pad_leading" for op in result["recipe"]["ops"])

    def test_validation_errors(self, server: RpcServer) -> None:
        cases = [
            {},
            {"source": {"kind": "nope"}},
            {"source": {"kind": "synthetic", "role": "cowbell"}},
            {"source": {"kind": "synthetic"}, "recipe": {"schema": "x", "version": 1, "ops": []}},
            {"source": {"kind": "synthetic"}, "recipe": {"schema": "ghostbreak.recipe", "version": 1, "ops": [{"op": "hpf"}]}},
            {"source": {"kind": "synthetic"}, "bit_depth": 8},
            {"source": {"kind": "synthetic"}, "extra": 1},
            {"source": str(Path("/no/such/file.wav"))},
        ]
        for params in cases:
            error = _err(server, "process.preview", params)
            assert error["code"] == INVALID_PARAMS
            assert "detail" in error["data"]

    def test_cache_hit_rewrites_corrupt_file(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        result = _ok(server, "process.preview", {"source": {"seed": 7}, "recipe": HPF})
        path = Path(result["path"])
        path.write_bytes(b"not-a-wav")
        again = _ok(server, "process.preview", {"source": {"seed": 7}, "recipe": HPF})
        assert again["sha256"] == result["sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == result["sha256"]


class TestProcessCommit:
    def test_synthetic_commit_writes_pool_with_provenance(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        pool = _pool(tmp_path)
        result = _ok(
            server,
            "process.commit",
            {
                "source": {"kind": "synthetic", "role": "kick", "seed": 1},
                "audio_pool": str(pool),
                "recipe": HPF,
            },
        )
        assert result["schema"] == COMMIT_SCHEMA
        assert result["pad_leading"] is False
        path = Path(result["path"])
        assert path.parent == pool.resolve()
        assert path.name.startswith("kick-")
        assert path.suffix == ".wav"
        assert path.is_file()
        assert result["project_path"].startswith("../AUDIO/")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == result["sha256"]
        record = ProcessingRecord.from_dict(result["processing"])
        assert isinstance(record, DspProcessingRecord)
        assert record.recipe_name == result["recipe_name"]
        assert Recipe.from_record(record) == Recipe.from_dict(HPF)

    def test_path_commit_does_not_mutate_source_or_write_binaries(
        self, server: RpcServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("writer called")

        monkeypatch.setattr(kitbanks, "write_kit_banks", forbidden)
        monkeypatch.setattr(chain_module, "write_chain", forbidden)
        source = _write_kick(tmp_path / "in" / "kick.wav", seed=3)
        before = source.read_bytes()
        pool = _pool(tmp_path)
        result = _ok(
            server,
            "process.commit",
            {"source": str(source), "audio_pool": str(pool), "recipe": EMPTY},
        )
        assert source.read_bytes() == before
        assert result["pad_leading"] is False
        assert result["byte_copied"] is True
        assert Path(result["path"]).read_bytes() == before
        assert not list(tmp_path.rglob("*.ot"))
        assert not list(tmp_path.rglob("markers.work"))

    def test_default_recipe_has_no_pad(self, server: RpcServer, tmp_path: Path) -> None:
        pool = _pool(tmp_path)
        result = _ok(
            server,
            "process.commit",
            {"source": {"seed": 0}, "audio_pool": str(pool)},
        )
        assert result["pad_leading"] is False
        assert result["recipe_name"] == "default"
        assert result["path"].endswith("/kick.wav")

    def test_opt_in_pad_leading(self, server: RpcServer, tmp_path: Path) -> None:
        pool = _pool(tmp_path)
        plain = _ok(
            server,
            "process.commit",
            {"source": {"role": "snare", "seed": 2}, "audio_pool": str(pool)},
        )
        padded = _ok(
            server,
            "process.commit",
            {
                "source": {"role": "snare", "seed": 2},
                "audio_pool": str(pool),
                "recipe": PAD,
            },
        )
        assert padded["pad_leading"] is True
        assert padded["frames"] == plain["frames"] + 441
        assert padded["processing"]["pad_leading_frames"] == 441
        assert Recipe.from_dict(padded["recipe"]) == Recipe((PadLeadingOp(frames=441),))

    def test_commit_matches_direct_python(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        pool = _pool(tmp_path)
        params = {
            "source": {"role": "clap", "seed": 5},
            "audio_pool": str(pool),
            "recipe": HPF,
        }
        via_rpc = _ok(server, "process.commit", params)
        direct = commit_recipe(
            params["source"], params["audio_pool"], params["recipe"]
        ).to_dict()
        # Paths differ only if a second import allocated a new name; first commit wins.
        assert via_rpc["sha256"] == direct["sha256"]
        assert via_rpc["recipe_fingerprint"] == direct["recipe_fingerprint"]
        assert via_rpc["processing"] == direct["processing"]

    def test_validation_errors(self, server: RpcServer, tmp_path: Path) -> None:
        pool = _pool(tmp_path)
        cases = [
            {"source": {"seed": 0}},
            {"audio_pool": str(pool)},
            {"source": {"seed": 0}, "audio_pool": str(tmp_path / "not-audio")},
            {
                "source": {"seed": 0},
                "audio_pool": str(pool),
                "recipe": {"schema": "ghostbreak.recipe", "version": 99, "ops": []},
            },
            {"source": {"seed": 0}, "audio_pool": str(pool), "container": "flac"},
        ]
        for params in cases:
            assert _err(server, "process.commit", params)["code"] == INVALID_PARAMS


class TestPreviewCommitParity:
    def test_preview_sha_stable_across_commit_side_effects(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        source = {"role": "open_hat", "seed": 8}
        preview = _ok(server, "process.preview", {"source": source, "recipe": HPF})
        _ok(
            server,
            "process.commit",
            {
                "source": source,
                "audio_pool": str(_pool(tmp_path)),
                "recipe": HPF,
            },
        )
        again = _ok(server, "process.preview", {"source": source, "recipe": HPF})
        assert again["sha256"] == preview["sha256"]
        assert Path(preview["path"]).read_bytes() == Path(again["path"]).read_bytes()


class TestFoldMonoOppositeChannels:
    """``L == -R`` cancels in the fold, so its loss in dB has no finite value."""

    @staticmethod
    def _assert_refused_fold(processing: dict[str, Any]) -> None:
        assert processing["fold_mono"] is True
        assert processing["folded"] is False
        assert processing["fold_reason"].startswith("corr_full_band -1.00")
        assert processing["lr_correlation"] == pytest.approx(-1.0)
        assert processing["mono_fold_loss_db"] is None
        assert ProcessingRecord.from_dict(processing).to_dict() == processing

    def test_preview_of_opposite_channels_returns_a_result(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        source = _write_inverted_stereo(tmp_path / "src" / "inverted.wav")
        result = _ok(server, "process.preview", {"source": str(source), "recipe": FOLD})
        assert result["channels"] == 2
        self._assert_refused_fold(result["processing"])

    def test_commit_of_opposite_channels_returns_a_result(
        self, server: RpcServer, tmp_path: Path
    ) -> None:
        source = _write_inverted_stereo(tmp_path / "src" / "inverted.wav")
        pool = _pool(tmp_path)
        result = _ok(
            server,
            "process.commit",
            {"source": str(source), "audio_pool": str(pool), "recipe": FOLD},
        )
        assert [path.name for path in pool.iterdir()] == [Path(result["path"]).name]
        assert result["channels"] == 2
        self._assert_refused_fold(result["processing"])


class TestLogHygiene:
    def test_result_paths_are_not_logged(
        self, server: RpcServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger=rpc_server.LOGGER_NAME)
        result = _ok(
            server,
            "process.preview",
            {"source": {"seed": 0}, "recipe": HPF},
        )
        text = "\n".join(record.getMessage() for record in caplog.records)
        assert result["path"] not in text
        assert not is_path_like(text)


class TestSubprocess:
    def test_ndjson_round_trip(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        pool = _pool(tmp_path)
        proc = _spawn(cache, "--quiet")
        assert proc.stdin and proc.stdout and proc.stderr

        def send(method: str, params: dict[str, Any], id: int) -> dict[str, Any]:
            message = {"jsonrpc": "2.0", "id": id, "method": method, "params": params}
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        preview = send(
            "process.preview",
            {"source": {"kind": "synthetic", "role": "kick", "seed": 0}, "recipe": HPF},
            1,
        )
        commit = send(
            "process.commit",
            {
                "source": {"kind": "synthetic", "role": "kick", "seed": 0},
                "audio_pool": str(pool),
                "recipe": EMPTY,
            },
            2,
        )
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
        assert preview["result"]["schema"] == PREVIEW_SCHEMA
        assert commit["result"]["schema"] == COMMIT_SCHEMA
        assert preview["result"]["pad_leading"] is False
        assert commit["result"]["pad_leading"] is False
        assert (cache.resolve() / f"{preview['result']['sha256']}.wav").is_file()
