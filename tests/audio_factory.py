"""Synthetic WAV helpers. Tests never read a real sample library."""

from __future__ import annotations

import hashlib
import struct
import wave
from pathlib import Path

import numpy as np


def write_pcm_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Write integer PCM with the stdlib ``wave`` module.

    ``pcm`` has shape ``(frames, channels)`` and dtype int16 or int32.
    int32 values must already lie in the 24-bit range; they are packed
    as 24-bit little-endian.
    """

    values = np.asarray(pcm)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    channels = int(values.shape[1])
    if values.dtype == np.int16:
        width = 2
        payload = np.ascontiguousarray(values, dtype="<i2").tobytes()
    else:
        width = 3
        packed = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
        low = (packed & 0xFF).astype(np.uint8)
        mid = ((packed >> 8) & 0xFF).astype(np.uint8)
        high = ((packed >> 16) & 0xFF).astype(np.uint8)
        payload = np.ascontiguousarray(np.column_stack((low, mid, high))).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)


def write_float32_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a little-endian 32-bit float WAV. ``samples`` is ``(frames, channels)``."""

    values = np.asarray(samples, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    channels = int(values.shape[1])
    payload = np.ascontiguousarray(values).tobytes()
    block = channels * 4
    fmt = struct.pack(
        "<HHIIHH",
        3,
        channels,
        sample_rate,
        sample_rate * block,
        block,
        32,
    )
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", payload)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _chunk(ident: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return ident + struct.pack("<I", len(payload)) + payload + pad


def sine(
    sample_rate: int,
    frequency: float,
    seconds: float,
    amplitude: float,
    channels: int = 1,
) -> np.ndarray:
    frames = int(round(seconds * sample_rate))
    time = np.arange(frames) / sample_rate
    column = amplitude * np.sin(2 * np.pi * frequency * time)
    if channels == 1:
        return column.reshape(-1, 1)
    return np.column_stack((column, 0.5 * column))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
