"""``ghostbreak-rpc``: JSON-RPC 2.0 sidecar for the studio app (#100)."""

from ghostbreak.rpc.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    KIT_NOT_FOUND,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RATINGS_LOG_CORRUPT,
    STORE_ERROR,
    TRIAL_ALREADY_RATED,
    TRIAL_NOT_FOUND,
    RpcError,
)
from ghostbreak.rpc.methods import METHODS, Context, Method
from ghostbreak.rpc.server import RpcServer, main

__all__ = [
    "Context",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "KIT_NOT_FOUND",
    "METHODS",
    "METHOD_NOT_FOUND",
    "Method",
    "PARSE_ERROR",
    "RATINGS_LOG_CORRUPT",
    "RpcError",
    "RpcServer",
    "STORE_ERROR",
    "TRIAL_ALREADY_RATED",
    "TRIAL_NOT_FOUND",
    "main",
]
