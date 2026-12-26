"""ghostbreak-rpc: JSON-RPC 2.0 framing, method parity and log hygiene."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.audition.ratings import is_path_like
from ghostbreak.generator import generate_bank
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.lockregistry import LOCK_ENTRIES, LockEntry, lock_registry
from ghostbreak.rpc import METHODS, RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
)

ROOT = Path(__file__).resolve().parents[1]


def _doc(count: int = 1, seed: int = 1) -> PatternDocument:
    return generate_pattern_bank(seed, count, ["house"])[0]


def _request(method: str, params: Any = None, id: Any = 1, **extra: Any) -> str:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if id is not ...:
        message["id"] = id
    if params is not None:
        message["params"] = params
    message.update(extra)
    return json.dumps(message)


@pytest.fixture()
def server(tmp_path: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache")


def _call(server: RpcServer, line: str) -> Any:
    out = server.handle_line(line)
    return None if out is None else json.loads(out)


def _error(response: dict[str, Any]) -> int:
    assert response["jsonrpc"] == "2.0"
    return response["error"]["code"]


class TestFraming:
    def test_success_response_echoes_id(self, server: RpcServer) -> None:
        for ident in (7, "abc", 2.5, None):
            response = _call(server, _request("locks.registry", id=ident))
            assert response["id"] == ident
            assert response["jsonrpc"] == "2.0"
            assert "error" not in response
            assert response["result"]["schema"] == "ghostbreak.locks/1"

    def test_response_is_one_compact_ascii_line(self, server: RpcServer) -> None:
        out = server.handle_line(_request("locks.registry"))
        assert out is not None and "\n" not in out
        out.encode("ascii")

    def test_params_may_be_omitted_or_empty(self, server: RpcServer) -> None:
        assert "result" in _call(server, _request("locks.registry"))
        assert "result" in _call(server, _request("locks.registry", {}))

    def test_notification_gets_no_response(self, server: RpcServer) -> None:
        assert server.handle_line(_request("locks.registry", id=...)) is None

    def test_notification_with_bad_method_is_silent(self, server: RpcServer) -> None:
        assert server.handle_line(_request("nope", id=...)) is None

    def test_str_and_bytes_lines_match(self, server: RpcServer) -> None:
        line = _request("locks.registry")
        assert server.handle_line(line) == server.handle_line(line.encode())


class TestErrorCodes:
    @pytest.mark.parametrize(
        "line",
        ["{", "not json", '{"jsonrpc": "2.0", "method": "x", "id": 1', "NaN", '{"a": Infinity}'],
    )
    def test_parse_error(self, server: RpcServer, line: str) -> None:
        response = _call(server, line)
        assert _error(response) == PARSE_ERROR == -32700
        assert response["id"] is None

    def test_invalid_utf8_is_parse_error(self, server: RpcServer) -> None:
        response = json.loads(server.handle_line(b'{"jsonrpc":"2.0","method":"\xff"}'))
        assert _error(response) == PARSE_ERROR

    @pytest.mark.parametrize(
        "line",
        [
            "1",
            '"text"',
            "null",
            "{}",
            '{"jsonrpc": "1.0", "method": "locks.registry", "id": 1}',
            '{"method": "locks.registry", "id": 1}',
            '{"jsonrpc": "2.0", "id": 1}',
            '{"jsonrpc": "2.0", "method": 5, "id": 1}',
            '{"jsonrpc": "2.0", "method": "locks.registry", "params": 5, "id": 1}',
            '{"jsonrpc": "2.0", "method": "locks.registry", "id": [1]}',
            '{"jsonrpc": "2.0", "method": "locks.registry", "id": true}',
            "[]",
        ],
    )
    def test_invalid_request(self, server: RpcServer, line: str) -> None:
        response = _call(server, line)
        assert _error(response) == INVALID_REQUEST == -32600
        assert response["id"] == (1 if '"id": 1' in line else None)

    def test_invalid_request_keeps_valid_id(self, server: RpcServer) -> None:
        response = _call(server, '{"jsonrpc": "1.0", "method": "x", "id": 9}')
        assert _error(response) == INVALID_REQUEST
        assert response["id"] == 9

    def test_method_not_found(self, server: RpcServer) -> None:
        response = _call(server, _request("no.such.method", id=3))
        assert _error(response) == METHOD_NOT_FOUND == -32601
        assert response["id"] == 3

    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("locks.registry", {"extra": 1}),
            ("locks.registry", [1]),
            ("pattern.render", {}),
            ("pattern.render", {"pattern": {"schema": "ghostbreak.pattern/1"}}),
            ("pattern.render", {"pattern": "text"}),
            ("pattern.render", {"pattern": None, "bogus": 1}),
            ("generate.bank", {"seed": "x"}),
            ("generate.bank", {"seed": True}),
            ("generate.bank", {"count": 0}),
            ("generate.bank", {"count": 17}),
            ("generate.bank", {"styles": ["nope"]}),
            ("generate.bank", {"styles": "DnB"}),
            ("generate.bank", {"groove": 3}),
            ("generate.bank", {"groove": {"intensity": 2}}),
            ("generate.bank", {"unknown": 1}),
        ],
    )
    def test_invalid_params(self, server: RpcServer, method: str, params: Any) -> None:
        response = _call(server, _request(method, params))
        assert _error(response) == INVALID_PARAMS == -32602
        assert response["id"] == 1
        assert response["error"]["data"]["detail"]

    @pytest.mark.parametrize(
        "extra",
        [
            {"kit": {"kind": "files"}},
            {"kit": {"family": "nope"}},
            {"kit": {"seed": -1}},
            {"kit": {"tracks": {"x": "kick"}}},
            {"kit": {"tracks": {"0": "tuba"}}},
            {"kit": {"unknown": 1}},
            {"kit": 5},
            {"tempo": "fast"},
            {"tempo": 0},
            {"scale": "2X"},
        ],
    )
    def test_invalid_render_options(
        self, server: RpcServer, extra: dict[str, Any]
    ) -> None:
        params = {"pattern": _doc().to_dict(), **extra}
        assert _error(_call(server, _request("pattern.render", params))) == INVALID_PARAMS

    def test_internal_error_hides_detail(
        self, server: RpcServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(params: Any, ctx: Any) -> Any:
            raise RuntimeError("/secret/place failed")

        monkeypatch.setitem(
            METHODS, "locks.registry", METHODS["locks.registry"].__class__(
                "locks.registry", lock_registry, boom
            )
        )
        response = _call(server, _request("locks.registry"))
        assert _error(response) == INTERNAL_ERROR == -32603
        assert "secret" not in json.dumps(response)
        assert "result" in _call(server, _request("generate.bank", {"count": 1}))


class TestOutOfRangeNumbers:
    @pytest.mark.parametrize(
        "line",
        [
            '{"jsonrpc":"2.0","id":1e999,"method":"locks.registry"}',
            '{"jsonrpc":"2.0","id":1,"method":"pattern.render","params":{"tempo":-1e999}}',
            '[{"jsonrpc":"2.0","id":1e999,"method":"locks.registry"}]',
        ],
    )
    def test_infinite_number_is_a_parse_error(self, server: RpcServer, line: str) -> None:
        response = _call(server, line)
        assert _error(response) == PARSE_ERROR
        assert response["id"] is None

    def test_server_keeps_serving_afterwards(self, server: RpcServer) -> None:
        stdin = io.BytesIO(
            b'{"jsonrpc":"2.0","id":1e999,"method":"nope"}\n'
            + _request("locks.registry", id=2).encode()
            + b"\n"
        )
        stdout = io.StringIO()
        assert server.serve(stdin, stdout) == 0
        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert _error(responses[0]) == PARSE_ERROR
        assert responses[1]["id"] == 2 and "result" in responses[1]


class TestNonFiniteResult:
    """A handler result JSON cannot encode is that request's internal error."""

    @pytest.fixture(params=[float("nan"), float("inf"), float("-inf")], ids=str)
    def bad_registry(
        self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = {"path": "/secret/place.wav", "nested": [{"value": request.param}]}
        monkeypatch.setitem(
            METHODS, "locks.registry", METHODS["locks.registry"].__class__(
                "locks.registry", lock_registry, lambda params, ctx: result
            )
        )

    @pytest.mark.usefixtures("bad_registry")
    def test_non_finite_result_does_not_stop_the_server(self, server: RpcServer) -> None:
        lines = [
            _request("locks.registry", id=1),
            _request("generate.bank", {"count": 1}, id=2),
        ]
        stdout = io.StringIO()
        assert server.serve(io.BytesIO("\n".join(lines).encode()), stdout) == 0
        bad, good = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert bad == {
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": INTERNAL_ERROR, "message": "Internal error"},
        }
        assert good["id"] == 2 and good["result"]["count"] == 1

    @pytest.mark.usefixtures("bad_registry")
    def test_non_finite_result_fails_only_its_batch_item(self, server: RpcServer) -> None:
        batch = [
            json.loads(_request("generate.bank", {"count": 1}, id=1)),
            json.loads(_request("locks.registry", id=2)),
            json.loads(_request("locks.registry", id=...)),
            json.loads(_request("generate.bank", {"count": 1}, id=3)),
        ]
        responses = json.loads(server.handle_line(json.dumps(batch)))
        assert [r["id"] for r in responses] == [1, 2, 3]
        assert "result" in responses[0] and "result" in responses[2]
        assert _error(responses[1]) == INTERNAL_ERROR

    @pytest.mark.usefixtures("bad_registry")
    def test_non_finite_result_is_logged_as_a_failure(
        self, server: RpcServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger=rpc_server.LOGGER_NAME)
        server.handle_line(_request("locks.registry"))
        assert [record.getMessage() for record in caplog.records] == ["request failed"]
        fields = caplog.records[0].rpc
        assert fields["code"] == INTERNAL_ERROR
        assert fields["exception"] == "ValueError"
        assert "secret" not in json.dumps(fields)


class TestBatch:
    def test_batch_returns_array_in_order(self, server: RpcServer) -> None:
        batch = [
            json.loads(_request("locks.registry", id=1)),
            json.loads(_request("generate.bank", {"count": 1}, id="b")),
            json.loads(_request("nope", id=3)),
            json.loads(_request("locks.registry", id=...)),
        ]
        responses = json.loads(server.handle_line(json.dumps(batch)))
        assert [r["id"] for r in responses] == [1, "b", 3]
        assert "result" in responses[0] and "result" in responses[1]
        assert _error(responses[2]) == METHOD_NOT_FOUND

    def test_batch_with_invalid_entries(self, server: RpcServer) -> None:
        responses = json.loads(server.handle_line('[1, {"jsonrpc":"2.0","method":"locks.registry","id":2}]'))
        assert _error(responses[0]) == INVALID_REQUEST
        assert responses[0]["id"] is None
        assert responses[1]["id"] == 2

    def test_all_notification_batch_is_silent(self, server: RpcServer) -> None:
        batch = [json.loads(_request("locks.registry", id=...))] * 2
        assert server.handle_line(json.dumps(batch)) is None

    def test_empty_batch_is_invalid_request(self, server: RpcServer) -> None:
        assert _error(_call(server, "[]")) == INVALID_REQUEST


class TestParity:
    def test_every_method_has_a_parity_case(self) -> None:
        assert set(METHODS) == {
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

    def test_methods_target_public_functions(self) -> None:
        assert METHODS["pattern.render"].target is render_pattern
        assert METHODS["generate.bank"].target is generate_pattern_bank
        assert METHODS["locks.registry"].target is lock_registry

    def test_locks_registry(self, server: RpcServer) -> None:
        result = _call(server, _request("locks.registry"))["result"]
        assert result == json.loads(json.dumps(lock_registry()))
        assert [lock["index"] for lock in result["locks"]] == list(range(32))
        assert result["counts"] == {"known": 1, "inferred": 17, "unknown": 14}
        by_key = {lock["key"]: lock for lock in result["locks"]}
        assert by_key["sample_lock"]["status"] == "known"
        assert by_key["sample_lock"]["document_field"] == "sample_lock"
        assert by_key["vol"]["index"] == 15

    def test_locks_registry_accepts_other_entries(self) -> None:
        extra = LockEntry(40 - 10, "x", "P", "L", "unknown", "s", "r", writer="none")
        custom = lock_registry([extra])
        assert [lock["key"] for lock in custom["locks"]] == ["x"]
        assert custom["counts"] == {"known": 0, "inferred": 0, "unknown": 1}
        with pytest.raises(ValueError):
            lock_registry([extra, extra])
        with pytest.raises(TypeError):
            lock_registry([object()])  # type: ignore[list-item]
        assert len(LOCK_ENTRIES) == 32

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"seed": 5, "count": 3},
            {"seed": 2, "count": 4, "styles": ["DnB", "jungle"]},
            {"seed": 9, "count": 2, "groove": {"intensity": 0.5}},
            {"seed": 9, "count": 2, "groove": {"seed": 4, "intensity": 1}},
        ],
    )
    def test_generate_bank(self, server: RpcServer, params: dict[str, Any]) -> None:
        result = _call(server, _request("generate.bank", params))["result"]
        groove = params.get("groove") or {}
        direct = generate_pattern_bank(
            params.get("seed", 0),
            params.get("count", 16),
            params.get("styles"),
            groove_seed=groove.get("seed"),
            groove_intensity=groove.get("intensity", 0.0),
        )
        assert result["count"] == len(direct)
        assert result["patterns"] == [doc.to_dict() for doc in direct]

    def test_generate_bank_wraps_generator(self) -> None:
        breaks = generate_bank(5, 3, ["house"])
        docs = generate_pattern_bank(5, 3, ["house"])
        assert [d.to_break() for d in docs] == breaks
        assert all(d.provenance.seed == 5 for d in docs)
        assert all(d.groove.source == "none" for d in docs)
        grooved = generate_pattern_bank(5, 3, ["house"], groove_intensity=1.0)
        assert [d.groove.pattern_index for d in grooved] == [0, 1, 2]
        assert any(d.offsets() for d in grooved)
        assert [d.to_break() for d in grooved] == breaks

    @pytest.mark.parametrize(
        "extra",
        [
            {},
            {"kit": {"family": "dark-lofi", "seed": 3}},
            {"tempo": 140, "scale": "1/2X"},
            {"kit": {"tracks": {"0": "kick", "2": "shaker"}}, "scale": "1/4X"},
        ],
    )
    def test_pattern_render(
        self, server: RpcServer, tmp_path: Path, extra: dict[str, Any]
    ) -> None:
        document = generate_pattern_bank(4, 1, ["jungle"], groove_intensity=1.0)[0]
        params = {"pattern": document.to_dict(), **extra}
        result = _call(server, _request("pattern.render", params))["result"]
        direct = render_pattern(
            document,
            extra.get("kit"),
            tempo=extra.get("tempo"),
            scale=extra.get("scale", "1X"),
            cache_dir=tmp_path / "cache",
        )
        assert result == json.loads(json.dumps(direct.to_dict()))
        wav = Path(result["path"])
        assert wav.name == f"{result['sha256']}.wav"
        assert hashlib.sha256(wav.read_bytes()).hexdigest() == result["sha256"]
        assert result["pattern_id"] == document.id

    def test_render_is_deterministic_and_cached(self, server: RpcServer) -> None:
        params = {"pattern": _doc().to_dict()}
        first = _call(server, _request("pattern.render", params))["result"]
        wav = Path(first["path"])
        mtime = wav.stat().st_mtime_ns
        second = _call(server, _request("pattern.render", params))["result"]
        assert first == second
        assert wav.stat().st_mtime_ns == mtime
        assert [p.name for p in wav.parent.iterdir()] == [wav.name]

    def test_corrupt_cache_file_is_rewritten(self, server: RpcServer) -> None:
        params = {"pattern": _doc().to_dict()}
        result = _call(server, _request("pattern.render", params))["result"]
        wav = Path(result["path"])
        good = wav.read_bytes()
        wav.write_bytes(b"corrupt")
        again = _call(server, _request("pattern.render", params))["result"]
        assert again == result
        assert wav.read_bytes() == good

    def test_render_defaults_to_studio_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GHOSTBREAK_STUDIO_CACHE", raising=False)
        result = render_pattern(_doc())
        assert result.path.parent == (tmp_path / "data" / "private" / "studio-cache").resolve()

    def test_cache_dir_from_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GHOSTBREAK_STUDIO_CACHE", str(tmp_path / "env-cache"))
        result = _call(RpcServer(), _request("pattern.render", {"pattern": _doc().to_dict()}))
        assert Path(result["result"]["path"]).parent == (tmp_path / "env-cache").resolve()


class TestLogHygiene:
    HOSTILE = [
        _request("/etc/passwd", id="/tmp/x.wav"),
        _request("../up", {"pattern": "/" + "home" + "/me/a.json"}, id=1),
        _request("locks.registry", id="C:\\temp\\id"),
        _request("locks.registry", {"/tmp/key": 1}, id=2),
        _request("pattern.render", {"pattern": {"schema": "/not/a/schema"}}, id=3),
        _request("pattern.render", {"pattern": _doc().to_dict(), "kit": {"family": "/x"}}, id=4),
        '{"jsonrpc":"2.0","method":"/p/q","id":{"a":"/b"}}',
        "garbage /tmp/path",
        "[1, 2]",
    ]

    def _walk(self, value: Any, seen: list[str]) -> None:
        if isinstance(value, str):
            seen.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                self._walk(key, seen)
                self._walk(item, seen)
        elif isinstance(value, list):
            for item in value:
                self._walk(item, seen)

    def test_no_path_like_value_in_any_record(
        self, server: RpcServer, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        good = _request("pattern.render", {"pattern": _doc().to_dict()}, id=99)
        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            responses = [_call(server, line) for line in [*self.HOSTILE, good]]
        assert caplog.records
        wav_path = responses[-1]["result"]["path"]
        for record in caplog.records:
            strings: list[str] = [record.getMessage()]
            self._walk(getattr(record, "rpc", {}), strings)
            for text in strings:
                assert not is_path_like(text), text
                assert wav_path not in text
                assert str(tmp_path) not in text
                assert ".wav" not in text
            assert record.exc_info is None

    def test_formatted_stderr_is_path_free(self, tmp_path: Path) -> None:
        stream = io.StringIO()
        rpc_server.configure_logging(stream)
        try:
            server = RpcServer(cache_dir=tmp_path / "cache")
            lines = [*self.HOSTILE, _request("pattern.render", {"pattern": _doc().to_dict()})]
            responses = [_call(server, line) for line in lines]
        finally:
            rpc_server._log.handlers.clear()
            rpc_server._log.propagate = True
        text = stream.getvalue()
        assert text
        for raw in text.splitlines():
            record = json.loads(raw)
            strings: list[str] = []
            self._walk(record, strings)
            assert not any(is_path_like(s) for s in strings), raw
        assert responses[-1]["result"]["path"] not in text
        assert str(tmp_path) not in text
        assert "Traceback" not in text

    def test_filter_scrubs_extra_fields(self) -> None:
        record = logging.LogRecord("x", logging.INFO, "f", 1, "ok", None, None)
        record.rpc = {"id": "/tmp/a"}
        rpc_server._PathSafeFilter().filter(record)
        assert record.rpc == {"id": "<redacted>"}

    def test_scrub_redacts(self) -> None:
        assert rpc_server.scrub({"a/b": ["c:\\d", "ok", {"k": "../x"}]}) == {
            "<redacted>": ["<redacted>", "ok", {"k": "<redacted>"}]
        }

    def test_internal_error_logs_class_only(
        self,
        server: RpcServer,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def boom(params: Any, ctx: Any) -> Any:
            raise RuntimeError("/private/dir/file.wav")

        method = METHODS["locks.registry"]
        monkeypatch.setitem(
            METHODS, "locks.registry", type(method)("locks.registry", lock_registry, boom)
        )
        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            _call(server, _request("locks.registry"))
        text = json.dumps([getattr(r, "rpc", {}) for r in caplog.records])
        assert "RuntimeError" in text
        assert "private" not in text


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])]
    )
    return env


def _spawn(cache: Path, *args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "ghostbreak.rpc", "--cache-dir", str(cache), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_subprocess_env(),
        cwd=ROOT,
    )


class TestStdioSubprocess:
    def test_sequential_calls_then_eof(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        proc = _spawn(cache)
        assert proc.stdin and proc.stdout and proc.stderr

        def send(line: str) -> dict[str, Any]:
            proc.stdin.write(line.encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        registry = send(_request("locks.registry", id=1))
        assert registry["id"] == 1 and "result" in registry
        bank = send(_request("generate.bank", {"seed": 3, "count": 2}, id=2))
        assert bank["result"]["count"] == 2
        render = send(
            _request("pattern.render", {"pattern": bank["result"]["patterns"][0]}, id=3)
        )
        assert Path(render["result"]["path"]).is_file()
        assert Path(render["result"]["path"]).parent == cache.resolve()
        assert _error(send("not json")) == PARSE_ERROR
        assert _error(send(_request("nope", id=4))) == METHOD_NOT_FOUND
        proc.stdin.write(b"\n   \n")
        proc.stdin.flush()
        batch = json.dumps(
            [json.loads(_request("locks.registry", id=5)), json.loads(_request("nope", id=6))]
        )
        responses = send(batch)
        assert [r["id"] for r in responses] == [5, 6]

        proc.stdin.close()
        assert proc.wait(timeout=20) == 0
        assert proc.stdout.read() == b""
        stderr = proc.stderr.read().decode()
        proc.stdout.close()
        proc.stderr.close()

        assert stderr
        for raw in stderr.splitlines():
            record = json.loads(raw)
            strings: list[str] = []
            TestLogHygiene()._walk(record, strings)
            assert not any(is_path_like(s) for s in strings), raw
        assert str(tmp_path) not in stderr
        assert render["result"]["path"] not in stderr
        assert json.loads(stderr.splitlines()[-1])["event"] == "eof"

    def test_eof_with_no_input_exits_cleanly(self, tmp_path: Path) -> None:
        proc = _spawn(tmp_path / "cache", "--quiet")
        out, err = proc.communicate(b"", timeout=20)
        assert proc.returncode == 0
        assert out == b""
        assert err == b""

    def test_stdout_carries_protocol_only(self, tmp_path: Path) -> None:
        proc = _spawn(tmp_path / "cache")
        lines = [
            _request("locks.registry", id=1),
            "oops",
            _request("generate.bank", {"count": 1}, id=2),
        ]
        out, _err = proc.communicate(("\n".join(lines) + "\n").encode(), timeout=30)
        assert proc.returncode == 0
        parsed = [json.loads(line) for line in out.decode().splitlines()]
        assert [p["id"] for p in parsed] == [1, None, 2]

    def test_last_line_without_newline_is_handled(self, tmp_path: Path) -> None:
        proc = _spawn(tmp_path / "cache")
        out, _ = proc.communicate(_request("locks.registry", id=8).encode(), timeout=20)
        assert proc.returncode == 0
        assert json.loads(out)["id"] == 8

    def test_serve_stops_quietly_when_stdout_closes(self, tmp_path: Path) -> None:
        class Closed(io.StringIO):
            def write(self, text: str) -> int:
                raise BrokenPipeError

        server = RpcServer(cache_dir=tmp_path)
        stdin = io.BytesIO((_request("locks.registry") + "\n").encode())
        assert server.serve(stdin, Closed()) == 0


class TestPackaging:
    def test_console_script_registered(self) -> None:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert data["project"]["scripts"]["ghostbreak-rpc"] == "ghostbreak.rpc.server:main"
        from ghostbreak.rpc.server import main

        assert callable(main)
