"""Read and write the WAV and AIFF files the Octatrack accepts.

PCM is decoded to float64 in the range used by integer WAV/AIFF: a full-scale
positive 16-bit sample is ``32767 / 32768``, not ``1``. Nothing here resamples
or dithers. Byte-identical copies are decided from the header, then the
original bytes are written back unchanged.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ghostbreak.samples.manifest import MAX_SOURCE_BYTES

_PCM = "pcm"
_FLOAT = "float"


class UnsupportedAudio(ValueError):
    """The file is not PCM or float WAV/AIFF we can import."""


@dataclass(frozen=True)
class AudioInfo:
    container: str
    sample_format: str
    sample_rate: int
    channels: int
    bits: int
    frames: int
    # Plain PCM is a format-tag-1 WAV or a big-endian FORM AIFF. Extensible
    # WAV and AIFC are decoded, then rewritten as plain PCM. They are not
    # copied byte for byte: the manual names WAV and AIFF, not those variants.
    plain_pcm: bool = True


@dataclass(frozen=True)
class AudioData:
    """Decoded audio. ``samples`` has shape ``(frames, channels)``."""

    samples: np.ndarray
    info: AudioInfo


def probe(path: Path) -> AudioInfo:
    """Read the header and return the format. Does not decode samples."""

    return probe_bytes(_read_limited(path))


def probe_bytes(blob: bytes) -> AudioInfo:
    """:func:`probe` for a file already in memory."""

    return _parse(blob).info


def read_audio(path: Path) -> AudioData:
    """Decode a WAV or AIFF file to float64."""

    return decode_audio(_read_limited(path))


def decode_audio(blob: bytes) -> AudioData:
    """:func:`read_audio` for a file already in memory."""

    parsed = _parse(blob)
    samples = _decode(blob, parsed)
    return AudioData(samples=samples, info=parsed.info)


def encode_wav(pcm: np.ndarray, sample_rate: int, bits: int) -> bytes:
    """Encode interleaved integer PCM as a WAV file. ``bits`` is 16 or 24."""

    if bits not in (16, 24):
        raise UnsupportedAudio("WAV output is 16- or 24-bit")
    if pcm.ndim != 2:
        raise UnsupportedAudio("PCM must have shape (frames, channels)")
    channels = pcm.shape[1]
    if bits == 16:
        frames = np.ascontiguousarray(pcm, dtype="<i2").tobytes()
        width = 2
    else:
        frames = _encode_24(pcm, little=True)
        width = 3
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)
    return buffer.getvalue()


def encode_aiff(pcm: np.ndarray, sample_rate: int, bits: int) -> bytes:
    """Encode interleaved integer PCM as an uncompressed AIFF file."""

    if bits not in (16, 24):
        raise UnsupportedAudio("AIFF output is 16- or 24-bit")
    if pcm.ndim != 2:
        raise UnsupportedAudio("PCM must have shape (frames, channels)")
    channels = int(pcm.shape[1])
    frames = int(pcm.shape[0])
    if bits == 16:
        payload = np.ascontiguousarray(pcm, dtype=">i2").tobytes()
    else:
        payload = _encode_24(pcm, little=False)
    comm = struct.pack(">hIh", channels, frames, bits) + _extended_80(float(sample_rate))
    ssnd = struct.pack(">II", 0, 0) + payload
    return _form(b"AIFF", [(b"COMM", comm), (b"SSND", ssnd)])


def _read_limited(path: Path) -> bytes:
    size = path.stat().st_size
    if size > MAX_SOURCE_BYTES:
        raise UnsupportedAudio(
            f"{path.name} is {size} bytes; the importer stops at {MAX_SOURCE_BYTES} bytes"
        )
    if size == 0:
        raise UnsupportedAudio(f"{path.name} is empty")
    with path.open("rb") as handle:
        return handle.read()


@dataclass(frozen=True)
class _Parsed:
    info: AudioInfo
    data_offset: int
    data_bytes: int
    little: bool
    unsigned8: bool


def _parse(blob: bytes) -> _Parsed:
    if blob[:4] == b"RIFF":
        return _parse_wav(blob)
    if blob[:4] == b"FORM":
        return _parse_aiff(blob)
    raise UnsupportedAudio("not a WAV or AIFF file")


def _parse_wav(blob: bytes) -> _Parsed:
    if len(blob) < 12 or blob[8:12] != b"WAVE":
        raise UnsupportedAudio("not a WAVE file")
    if blob[4:8] == b"\xff\xff\xff\xff":
        raise UnsupportedAudio("RF64 WAV is not supported")
    fmt = None
    data_at = None
    pos = 12
    while pos + 8 <= len(blob):
        ident = blob[pos : pos + 4]
        size = int.from_bytes(blob[pos + 4 : pos + 8], "little")
        start = pos + 8
        end = start + size
        if end > len(blob):
            raise UnsupportedAudio("WAV chunk extends past the end of the file")
        if ident == b"fmt " and fmt is None:
            fmt = blob[start:end]
        elif ident == b"data" and data_at is None:
            data_at = (start, size)
        pos = end + (size & 1)
    if fmt is None or data_at is None:
        raise UnsupportedAudio("WAV file is missing fmt or data")
    if len(fmt) < 16:
        raise UnsupportedAudio("WAV fmt chunk is too short")
    audio_format, channels, rate, _byte_rate, block_align, bits = struct.unpack(
        "<HHIIHH", fmt[:16]
    )
    sample_format = _PCM
    extensible = audio_format == 0xFFFE
    if extensible:
        audio_format, bits = _extensible_format(fmt, bits)
    if audio_format == 3:
        sample_format = _FLOAT
    elif audio_format != 1:
        raise UnsupportedAudio(f"WAV format tag {audio_format} is not PCM or float")
    _check_layout(channels, rate, bits, sample_format, block_align)
    offset, size = data_at
    if size % block_align != 0:
        raise UnsupportedAudio("WAV data chunk is not a whole number of frames")
    frames = size // block_align
    return _Parsed(
        info=AudioInfo(
            "wav", sample_format, rate, channels, bits, frames, plain_pcm=not extensible
        ),
        data_offset=offset,
        data_bytes=frames * block_align,
        little=True,
        unsigned8=sample_format == _PCM and bits == 8,
    )


def _extensible_format(fmt: bytes, bits: int) -> tuple[int, int]:
    if len(fmt) < 40:
        raise UnsupportedAudio("extensible WAV fmt chunk is too short")
    valid_bits = struct.unpack_from("<H", fmt, 18)[0]
    subformat = struct.unpack_from("<H", fmt, 24)[0]
    # Remainder of the GUID after the 16-bit format code: KSDATAFORMAT_SUBTYPE.
    guid_tail = fmt[26:40]
    expected = bytes.fromhex("000000001000800000aa00389b71")
    if guid_tail != expected:
        raise UnsupportedAudio("unsupported WAV subformat")
    if subformat not in (1, 3):
        raise UnsupportedAudio(f"WAV subformat {subformat} is not PCM or float")
    if valid_bits not in (0, bits):
        raise UnsupportedAudio(
            "WAV container width does not match the valid bit depth"
        )
    return subformat, bits


def _parse_aiff(blob: bytes) -> _Parsed:
    if len(blob) < 12:
        raise UnsupportedAudio("not an AIFF file")
    form = blob[8:12]
    if form not in (b"AIFF", b"AIFC"):
        raise UnsupportedAudio("not an AIFF or AIFC file")
    comm = None
    ssnd = None
    pos = 12
    while pos + 8 <= len(blob):
        ident = blob[pos : pos + 4]
        size = int.from_bytes(blob[pos + 4 : pos + 8], "big")
        start = pos + 8
        end = start + size
        if end > len(blob):
            raise UnsupportedAudio("AIFF chunk extends past the end of the file")
        if ident == b"COMM" and comm is None:
            comm = blob[start:end]
        elif ident == b"SSND" and ssnd is None:
            ssnd = (start, size)
        pos = end + (size & 1)
    if comm is None or ssnd is None:
        raise UnsupportedAudio("AIFF file is missing COMM or SSND")
    if len(comm) < 18:
        raise UnsupportedAudio("AIFF COMM chunk is too short")
    channels, frames, bits = struct.unpack(">hIh", comm[:8])
    rate = _integer_sample_rate(comm[8:18])
    little = False
    if form == b"AIFC":
        if len(comm) < 22:
            raise UnsupportedAudio("AIFC COMM chunk has no compression id")
        compression = comm[18:22]
        if compression == b"sowt":
            little = True
        elif compression not in (b"NONE", b"none"):
            raise UnsupportedAudio(
                "compressed AIFC is not supported (only NONE and sowt PCM)"
            )
    block_align = channels * (bits // 8)
    _check_layout(channels, rate, bits, _PCM, block_align)
    start, size = ssnd
    if size < 8:
        raise UnsupportedAudio("AIFF SSND chunk is too short")
    offset, _block = struct.unpack_from(">II", blob, start)
    if offset > size - 8:
        raise UnsupportedAudio("AIFF SSND offset extends past the chunk")
    data_offset = start + 8 + offset
    data_bytes = frames * block_align
    if data_bytes > size - 8 - offset:
        raise UnsupportedAudio("AIFF sound data extends past the SSND chunk")
    if data_offset + data_bytes > len(blob):
        raise UnsupportedAudio("AIFF sound data extends past the end of the file")
    return _Parsed(
        info=AudioInfo("aiff", _PCM, rate, channels, bits, frames, plain_pcm=form == b"AIFF"),
        data_offset=data_offset,
        data_bytes=data_bytes,
        little=little,
        unsigned8=False,
    )


def _check_layout(
    channels: int, rate: int, bits: int, sample_format: str, block_align: int
) -> None:
    if channels < 1:
        raise UnsupportedAudio("file has no channels")
    if rate < 1:
        raise UnsupportedAudio("sample rate is not a positive integer")
    allowed = (32, 64) if sample_format == _FLOAT else (8, 16, 24, 32)
    if bits not in allowed:
        raise UnsupportedAudio(f"{bits}-bit audio is not supported")
    width = bits // 8
    if block_align != channels * width:
        raise UnsupportedAudio("block align does not match channels and bit depth")


def _decode(blob: bytes, parsed: _Parsed) -> np.ndarray:
    info = parsed.info
    raw = blob[parsed.data_offset : parsed.data_offset + parsed.data_bytes]
    expected = info.frames * info.channels * (info.bits // 8)
    if len(raw) != expected:
        raise UnsupportedAudio("sound data length does not match the header")
    if info.sample_format == _FLOAT:
        if not parsed.little:
            raise UnsupportedAudio("big-endian float audio is not supported")
        dtype = np.dtype("<f4" if info.bits == 32 else "<f8")
        decoded = _array_from_bytes(raw, dtype).astype(np.float64)
        if not np.all(np.isfinite(decoded)):
            raise UnsupportedAudio("float audio contains NaN or infinity")
    else:
        decoded = _pcm_to_float(raw, info.bits, parsed.little, parsed.unsigned8)
    return decoded.reshape(info.frames, info.channels)


def _array_from_bytes(raw: bytes, dtype: np.dtype) -> np.ndarray:
    """View ``raw`` as ``dtype`` even when the chunk is not naturally aligned."""

    dtype = np.dtype(dtype)
    if len(raw) % dtype.itemsize != 0:
        raise UnsupportedAudio("sound data is truncated")
    owned = np.frombuffer(raw, dtype=np.uint8).copy()
    return owned.view(dtype)


def _pcm_to_float(raw: bytes, bits: int, little: bool, unsigned8: bool) -> np.ndarray:
    if bits == 8:
        if unsigned8:
            return (_array_from_bytes(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
        return _array_from_bytes(raw, np.int8).astype(np.float64) / 128.0
    if bits == 16:
        endian = "<" if little else ">"
        values = _array_from_bytes(raw, np.dtype(f"{endian}i2"))
        return values.astype(np.float64) / 32768.0
    if bits == 24:
        return _decode_24(raw, little) / 8388608.0
    endian = "<" if little else ">"
    values = _array_from_bytes(raw, np.dtype(f"{endian}i4"))
    return values.astype(np.float64) / 2147483648.0


def _decode_24(raw: bytes, little: bool) -> np.ndarray:
    if len(raw) % 3 != 0:
        raise UnsupportedAudio("truncated 24-bit audio")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    if little:
        low, mid, high = packed[:, 0], packed[:, 1], packed[:, 2]
    else:
        high, mid, low = packed[:, 0], packed[:, 1], packed[:, 2]
    values = (
        low.astype(np.int32)
        | (mid.astype(np.int32) << 8)
        | (high.astype(np.int32) << 16)
    )
    values = values.astype(np.int32, copy=True)
    values[values >= 0x800000] -= 0x1000000
    return values.astype(np.float64)


def _encode_24(pcm: np.ndarray, little: bool) -> bytes:
    values = np.ascontiguousarray(pcm, dtype=np.int32).reshape(-1)
    low = (values & 0xFF).astype(np.uint8)
    mid = ((values >> 8) & 0xFF).astype(np.uint8)
    high = ((values >> 16) & 0xFF).astype(np.uint8)
    if little:
        packed = np.column_stack((low, mid, high))
    else:
        packed = np.column_stack((high, mid, low))
    return np.ascontiguousarray(packed).tobytes()


def _form(kind: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
    body = bytearray(kind)
    for ident, payload in chunks:
        body += ident
        body += struct.pack(">I", len(payload))
        body += payload
        if len(payload) & 1:
            body += b"\x00"
    return b"FORM" + struct.pack(">I", len(body)) + bytes(body)


def _extended_80(value: float) -> bytes:
    """Encode a sample rate as an 80-bit IEEE extended float (AIFF)."""

    if value == 0.0:
        return bytes(10)
    sign = 0
    if value < 0:
        sign = 0x8000
        value = -value
    mantissa, exponent = math.frexp(value)
    mantissa *= 2.0
    exponent -= 1
    biased = exponent + 16383
    integer = int(round(mantissa * (1 << 63)))
    return struct.pack(">H", sign | biased) + integer.to_bytes(8, "big")


def _integer_sample_rate(data: bytes) -> int:
    """Return an AIFF sample rate that is an integer number of hertz.

    80-bit storage can hold a fractional rate. Rounding that to the nearest
    integer would turn 44100.4 Hz into a byte-copyable 44.1 kHz file.
    """

    value = _read_extended(data)
    if value <= 0:
        raise UnsupportedAudio("AIFF sample rate is not a positive finite number")
    nearest = round(value)
    if abs(value - nearest) > 1e-3:
        raise UnsupportedAudio("AIFF sample rate is not an integer number of hertz")
    return int(nearest)


def _read_extended(data: bytes) -> float:
    if len(data) != 10:
        raise UnsupportedAudio("AIFF sample rate is not an 80-bit float")
    sign_exp = int.from_bytes(data[:2], "big")
    sign = sign_exp & 0x8000
    exponent = sign_exp & 0x7FFF
    mantissa = int.from_bytes(data[2:], "big")
    if exponent == 0x7FFF or (exponent == 0 and mantissa != 0):
        raise UnsupportedAudio("AIFF sample rate is not a finite number")
    if exponent == 0 and mantissa == 0:
        return 0.0
    power = exponent - 16383
    if power > 63 or power < -63:
        raise UnsupportedAudio("AIFF sample rate is not a finite number")
    try:
        value = (mantissa / 2**63) * (2.0 ** power)
    except OverflowError as exc:
        raise UnsupportedAudio("AIFF sample rate is not a finite number") from exc
    if not math.isfinite(value):
        raise UnsupportedAudio("AIFF sample rate is not a finite number")
    return -value if sign else value
