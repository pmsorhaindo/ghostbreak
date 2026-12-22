"""JSON-RPC 2.0 error codes and the exception handlers raise."""

from __future__ import annotations

from typing import Any

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Application errors (JSON-RPC reserves -32000 to -32099 for the server).
TRIAL_NOT_FOUND = -32001
TRIAL_ALREADY_RATED = -32002
RATINGS_LOG_CORRUPT = -32003
STORE_ERROR = -32004
KIT_NOT_FOUND = -32005
PATTERN_NOT_FOUND = -32006

MESSAGES = {
    PARSE_ERROR: "Parse error",
    INVALID_REQUEST: "Invalid Request",
    METHOD_NOT_FOUND: "Method not found",
    INVALID_PARAMS: "Invalid params",
    INTERNAL_ERROR: "Internal error",
    TRIAL_NOT_FOUND: "Trial not found",
    TRIAL_ALREADY_RATED: "Trial already rated",
    RATINGS_LOG_CORRUPT: "Ratings log corrupt",
    STORE_ERROR: "Store error",
    KIT_NOT_FOUND: "Kit not found",
    PATTERN_NOT_FOUND: "Pattern not found",
}


class RpcError(Exception):
    """An error that becomes a JSON-RPC error object."""

    def __init__(self, code: int, message: str | None = None, data: Any = None) -> None:
        self.code = code
        self.message = message or MESSAGES.get(code, "Server error")
        self.data = data
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error


def invalid_params(detail: str) -> RpcError:
    return RpcError(INVALID_PARAMS, data={"detail": detail})
