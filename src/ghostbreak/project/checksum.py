"""Wrapping unsigned 16-bit checksum used by Octatrack ``.work`` files.

Banks sum bytes from index 20. Markers and arrangements sum from index 16.
The sum is stored big-endian in the last two bytes and is not part of itself.
Both ranges are the ones that match the 1.40 files surveyed for milestone 1.
While header bytes 16–19 are zero, the two starts agree; the writer still
uses the start documented for that file.
"""

from __future__ import annotations


def wrapping_sum(data: bytes | bytearray, start: int) -> int:
    """Sum ``data[start:-2]`` as a wrapping unsigned 16-bit integer."""

    if start < 0 or len(data) < start + 2:
        raise ValueError("checksum range does not fit in the file")
    total = 0
    for value in data[start:-2]:
        total = (total + value) & 0xFFFF
    return total


def store_checksum(data: bytearray, start: int) -> int:
    """Recompute the checksum and write it over the last two bytes."""

    value = wrapping_sum(data, start)
    data[-2] = (value >> 8) & 0xFF
    data[-1] = value & 0xFF
    return value


def stored_checksum(data: bytes | bytearray) -> int:
    """Read the big-endian checksum in the last two bytes."""

    if len(data) < 2:
        raise ValueError("file is too short to hold a checksum")
    return (data[-2] << 8) | data[-1]
