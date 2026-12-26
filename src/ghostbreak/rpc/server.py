"""JSON-RPC 2.0 over stdio as NDJSON: the ``ghostbreak-rpc`` sidecar.

One JSON value per line on stdin (an object, or an array for a batch), one
response line on stdout per request that has an ``id``. Notifications get no
response. EOF on stdin ends the loop with exit status 0.

Diagnostics go to stderr as JSON lines. Log records carry only method names
from the method table, numeric or non-path ids, status codes and timings.
Paths and audio filenames are redacted (the response still echoes its id),
tracebacks and exception messages are never logged, and result paths (``pattern.render``, ``kit.chain_preview``,
``rating.pair``, ``generate.candidates`` previews, ``process.preview``,
``process.commit``, ``kits.*``, ``patterns.audition``, ``banks.build``) are
never logged.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from ghostbreak.appdata import APP_DATA_ENV
from ghostbreak.audition.ratings import is_private_name
from ghostbreak.rpc.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RpcError,
)
from ghostbreak.rpc.methods import METHODS, Context

LOGGER_NAME = "ghostbreak.rpc"
CACHE_ENV = "GHOSTBREAK_STUDIO_CACHE"
TEST_CARD_ENV = "GHOSTBREAK_TEST_CARD"
REDACTED = "<redacted>"
JSONRPC = "2.0"

_log = logging.getLogger(LOGGER_NAME)


def scrub(value: Any) -> Any:
    """Return ``value`` with every path or audio filename replaced by a placeholder."""

    if isinstance(value, str):
        return REDACTED if is_private_name(value) else value
    if isinstance(value, Mapping):
        return {scrub(str(key)): scrub(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value]
    return value


class _PathSafeFilter(logging.Filter):
    """Last line of defence: no path or audio filename leaves through the handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = scrub(record.getMessage())
        record.args = None
        if hasattr(record, "rpc"):
            record.rpc = scrub(record.rpc)
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname.lower(),
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "rpc", {}))
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def configure_logging(stream: TextIO | None = None, level: int = logging.INFO) -> None:
    """Send ``ghostbreak.rpc`` records to ``stream`` (default stderr) as JSON lines."""

    handler = logging.StreamHandler(sys.stderr if stream is None else stream)
    handler.setFormatter(_JsonFormatter())
    handler.addFilter(_PathSafeFilter())
    _log.handlers[:] = [handler]
    _log.setLevel(level)
    _log.propagate = False


def _emit(level: int, event: str, **fields: Any) -> None:
    _log.log(level, event, extra={"rpc": scrub(fields)})


class RpcServer:
    """Dispatches JSON-RPC requests to :data:`ghostbreak.rpc.methods.METHODS`."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        ratings_path: str | Path | None = None,
        weights_path: str | Path | None = None,
        app_data: str | Path | None = None,
        test_card: str | Path | None = None,
    ) -> None:
        if cache_dir is None and os.environ.get(CACHE_ENV):
            cache_dir = os.environ[CACHE_ENV]
        test_card = test_card or os.environ.get(TEST_CARD_ENV) or None
        self.context = Context(
            cache_dir=None if cache_dir is None else Path(cache_dir),
            ratings_path=None if ratings_path is None else Path(ratings_path),
            weights_path=None if weights_path is None else Path(weights_path),
            app_data=None if app_data is None else Path(app_data),
            # Resolved once: a link swapped in later cannot move the boundary.
            test_card=None if test_card is None else Path(test_card).expanduser().resolve(),
        )

    def handle_line(self, line: bytes | str) -> str | None:
        """Handle one input line. Returns the response line, or ``None`` for none."""

        try:
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            message = json.loads(
                text, parse_constant=_reject_constant, parse_float=_finite_float
            )
        except (UnicodeDecodeError, ValueError, RecursionError):
            _emit(logging.WARNING, "parse error", code=PARSE_ERROR)
            return _error_response(None, RpcError(PARSE_ERROR))

        if isinstance(message, list):
            if not message:
                _emit(logging.WARNING, "invalid request", code=INVALID_REQUEST, batch=0)
                return _error_response(None, RpcError(INVALID_REQUEST))
            _emit(logging.INFO, "batch", size=len(message))
            responses = [r for r in (self._handle_one(item) for item in message) if r]
            return f"[{','.join(responses)}]" if responses else None
        return self._handle_one(message)

    def _handle_one(self, message: Any) -> str | None:
        """Handle one request. Returns its encoded response, or ``None`` for none."""

        if not isinstance(message, dict):
            _emit(logging.WARNING, "invalid request", code=INVALID_REQUEST)
            return _error_response(None, RpcError(INVALID_REQUEST))

        has_id = "id" in message
        request_id = message.get("id")
        if has_id and not _valid_id(request_id):
            _emit(logging.WARNING, "invalid request", code=INVALID_REQUEST)
            return _error_response(None, RpcError(INVALID_REQUEST))
        method_name = message.get("method")
        params = message.get("params", {})
        if (
            message.get("jsonrpc") != JSONRPC
            or not isinstance(method_name, str)
            or not isinstance(params, (dict, list))
        ):
            _emit(
                logging.WARNING,
                "invalid request",
                code=INVALID_REQUEST,
                **_id(has_id, request_id),
            )
            return _error_response(
                request_id if has_id else None, RpcError(INVALID_REQUEST)
            )

        method = METHODS.get(method_name)
        known = method is not None
        fields = {"method": method_name if known else "<unknown>", **_id(has_id, request_id)}
        started = time.perf_counter()
        try:
            if method is None:
                raise RpcError(METHOD_NOT_FOUND)
            if not isinstance(params, dict):
                raise RpcError(
                    INVALID_PARAMS, data={"detail": "params must be an object"}
                )
            result = method.handler(params, self.context)
        except RpcError as exc:
            error = exc
        except (TypeError, ValueError, KeyError) as exc:
            error = RpcError(INVALID_PARAMS, data={"detail": _detail(exc)})
        except Exception as exc:  # noqa: BLE001 - the loop must survive any handler bug
            error = RpcError(INTERNAL_ERROR)
            fields["exception"] = type(exc).__name__
        else:
            try:
                response = _reply(has_id, request_id, result=result)
            except Exception as exc:  # noqa: BLE001 - e.g. a NaN, which JSON cannot encode
                error = RpcError(INTERNAL_ERROR)
                fields["exception"] = type(exc).__name__
            else:
                _emit(
                    logging.INFO,
                    "request ok",
                    ms=_ms(started),
                    **fields,
                )
                return response

        _emit(logging.WARNING, "request failed", code=error.code, ms=_ms(started), **fields)
        return _reply(has_id, request_id, error=error)

    def serve(self, stdin: BinaryIO, stdout: TextIO) -> int:
        """Read NDJSON requests until EOF. Returns the process exit status."""

        _emit(logging.INFO, "ready", methods=sorted(METHODS))
        try:
            for raw in stdin:
                if not raw.strip():
                    continue
                response = self.handle_line(raw)
                if response is not None:
                    stdout.write(response + "\n")
                    stdout.flush()
        except BrokenPipeError:
            _emit(logging.INFO, "stdout closed")
            return 0
        _emit(logging.INFO, "eof")
        return 0


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _finite_float(text: str) -> float:
    """Refuse ``1e999``: it parses to ``inf``, which no response can encode."""

    value = float(text)
    if not math.isfinite(value):
        raise ValueError("number is out of range")
    return value


def _valid_id(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    return value is None or isinstance(value, (str, int, float))


def _id(has_id: bool, value: Any) -> dict[str, Any]:
    if has_id and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        return {"id": value}
    return {}


def _detail(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    return text[:500]


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def _error_response(request_id: Any, error: RpcError) -> str:
    return _dump({"jsonrpc": JSONRPC, "id": request_id, "error": error.to_dict()})


def _reply(
    has_id: bool,
    request_id: Any,
    *,
    result: Any = None,
    error: RpcError | None = None,
) -> str | None:
    if not has_id:
        return None
    if error is not None:
        return _error_response(request_id, error)
    return _dump({"jsonrpc": JSONRPC, "id": request_id, "result": result})


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-rpc",
        description="JSON-RPC 2.0 over stdio (NDJSON) for the ghostbreak studio app.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"render cache folder (default ${CACHE_ENV} or data/private/studio-cache)",
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=None,
        help="pattern ratings log for rating.* and prefs.* (default data/private/ratings/pattern-ab.jsonl)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="pattern weights file for prefs.* (default data/private/pattern-weights.json)",
    )
    parser.add_argument(
        "--app-data",
        type=Path,
        default=None,
        help=(
            "library folder for patterns, kits, sample sources and ratings "
            f"(default ${APP_DATA_ENV} or the per-user data folder)"
        ),
    )
    parser.add_argument(
        "--test-card",
        type=Path,
        default=None,
        help=f"the only folder banks.build may write in (default ${TEST_CARD_ENV}; unset disables banks.build)",
    )
    parser.add_argument("--quiet", action="store_true", help="only log warnings")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(level=logging.WARNING if args.quiet else logging.INFO)
    out = sys.stdout
    # Keep stray prints from libraries off the protocol channel.
    sys.stdout = sys.stderr
    try:
        server = RpcServer(
            args.cache_dir, args.ratings, args.weights, args.app_data, args.test_card
        )
        return server.serve(sys.stdin.buffer, out)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
