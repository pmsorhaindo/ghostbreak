"""``ghostbreak-rpc``: JSON-RPC 2.0 sidecar for the studio app (#100)."""

from ghostbreak.rpc.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RpcError,
)
from ghostbreak.rpc.methods import METHODS, Context, Method
from ghostbreak.rpc.server import RpcServer, main

__all__ = [
    "Context",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHODS",
    "METHOD_NOT_FOUND",
    "Method",
    "PARSE_ERROR",
    "RpcError",
    "RpcServer",
    "main",
]
