"""Deterministic slice-chain WAV builder and its manifest (#106, F3-B).

A chain concatenates up to 64 hits into one WAV so that the Octatrack can
address each hit as a slice of a single sample slot (research note
``docs/research/slice-chains.md``). This module only builds the audio and
records where every slice sits. It never writes ``markers.work``, ``.ot`` or
any project file: the slice marker encoding is still unverified on hardware
(#110, scenarios A17-A19).

Frame offsets are measured in sample frames from the start of the chain WAV.
A stereo frame counts once. Whether the Octatrack stores slice ends as
exclusive, inclusive or not at all is unverified until capture A17 (#110); the
manifest uses an exclusive ``end`` and a converter must translate. For slice
``i``:

* ``start`` is the first frame of the hit.
* ``end`` is one past the last frame of the hit (exclusive), so
  ``end - start`` is the hit's length.
* ``loop`` is an absolute frame inside ``[start, end)`` or ``None`` when the
  slice has no loop point.

Consecutive slices are separated by exactly ``guard_frames`` frames of digital
silence, so ``slices[i + 1].start == slices[i].end + guard_frames``. The chain
ends on the last hit's ``end``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.samples.audio import encode_wav
from ghostbreak.samples.resample import TARGET_RATE

MAX_SLICES = 64
# CREATE SLICE GRID offers these counts (manual OS 1.40C). A hand-edited
# slice array may hold any count from 1 to MAX_SLICES, so builds are not
# limited to these.
SLICE_GRID_COUNTS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
# Canonical 44-byte header written by ``encode_wav``: RIFF, fmt and data chunks.
WAV_HEADER_BYTES = 44
MANIFEST_SCHEMA = "ghostbreak.slice-chain"
MANIFEST_VERSION = 1
# markers.work stores frame positions as big-endian u32.
MAX_FRAME_OFFSET = 0xFFFFFFFF

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PCM_LIMITS = {16: (-(1 << 15), (1 << 15) - 1), 24: (-(1 << 23), (1 << 23) - 1)}


class ChainError(ValueError):
    """A chain cannot be built or a manifest is invalid."""


@dataclass(frozen=True)
class SourceHit:
    """Where a slice came from, and what the builder did to it."""

    hit_id: str
    source_path: str | None
    source_sha256: str | None
    role: str | None
    source_frames: int
    trim_head: int
    trim_tail: int
    pcm_sha256: str

    def __post_init__(self) -> None:
        _require_text(self.hit_id, "hit_id")
        for name in ("source_path", "role"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ChainError(f"{name} must be a string or None")
        if self.source_sha256 is not None and not _is_sha256(self.source_sha256):
            raise ChainError("source_sha256 must be 64 lowercase hex digits or None")
        if not _is_sha256(self.pcm_sha256):
            raise ChainError("pcm_sha256 must be 64 lowercase hex digits")
        _require_int(self.source_frames, "source_frames", minimum=1)
        _require_int(self.trim_head, "trim_head", minimum=0)
        _require_int(self.trim_tail, "trim_tail", minimum=0)
        if self.trim_head + self.trim_tail >= self.source_frames:
            raise ChainError("trims leave no frames of the source hit")

    @property
    def kept_frames(self) -> int:
        return self.source_frames - self.trim_head - self.trim_tail

    def to_json(self) -> dict[str, Any]:
        return {
            "hit_id": self.hit_id,
            "pcm_sha256": self.pcm_sha256,
            "role": self.role,
            "source_frames": self.source_frames,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "trim_head": self.trim_head,
            "trim_tail": self.trim_tail,
        }

    @classmethod
    def from_json(cls, raw: object) -> SourceHit:
        data = _exact_object(
            raw,
            "source hit",
            {
                "hit_id",
                "pcm_sha256",
                "role",
                "source_frames",
                "source_path",
                "source_sha256",
                "trim_head",
                "trim_tail",
            },
        )
        return cls(**data)


@dataclass(frozen=True)
class ChainSlice:
    """One slice of the chain: frame offsets and the hit behind it."""

    index: int
    start: int
    end: int
    loop: int | None
    source: SourceHit

    def __post_init__(self) -> None:
        _require_int(self.index, "slice index", minimum=0)
        _require_int(self.start, "slice start", minimum=0, maximum=MAX_FRAME_OFFSET)
        _require_int(self.end, "slice end", minimum=1, maximum=MAX_FRAME_OFFSET)
        if self.end <= self.start:
            raise ChainError(f"slice {self.index}: end must be after start")
        if self.loop is not None:
            _require_int(self.loop, "slice loop", minimum=0)
            if not self.start <= self.loop < self.end:
                raise ChainError(f"slice {self.index}: loop must lie in [start, end)")
        if not isinstance(self.source, SourceHit):
            raise ChainError("slice source must be a SourceHit")
        if self.end - self.start != self.source.kept_frames:
            raise ChainError(
                f"slice {self.index}: length {self.end - self.start} does not "
                f"match the {self.source.kept_frames} kept source frames"
            )

    @property
    def frames(self) -> int:
        return self.end - self.start

    def to_json(self) -> dict[str, Any]:
        return {
            "end": self.end,
            "index": self.index,
            "loop": self.loop,
            "source": self.source.to_json(),
            "start": self.start,
        }

    @classmethod
    def from_json(cls, raw: object) -> ChainSlice:
        data = _exact_object(raw, "slice", {"end", "index", "loop", "source", "start"})
        return cls(
            index=data["index"],
            start=data["start"],
            end=data["end"],
            loop=data["loop"],
            source=SourceHit.from_json(data["source"]),
        )


@dataclass(frozen=True)
class ChainManifest:
    """Layout of a chain WAV. Serialises to canonical JSON."""

    sample_rate: int
    channels: int
    bits: int
    guard_frames: int
    zero_cross_window: int
    total_frames: int
    wav_bytes: int
    wav_sha256: str
    slices: tuple[ChainSlice, ...]

    def __post_init__(self) -> None:
        _require_int(self.sample_rate, "sample_rate", minimum=1)
        _require_int(self.channels, "channels", minimum=1)
        if self.channels not in (1, 2):
            raise ChainError("channels must be 1 or 2")
        if isinstance(self.bits, bool) or not isinstance(self.bits, int):
            raise ChainError("bits must be the integer 16 or 24")
        if self.bits not in _PCM_LIMITS:
            raise ChainError("bits must be 16 or 24")
        _require_int(self.guard_frames, "guard_frames", minimum=0)
        _require_int(self.zero_cross_window, "zero_cross_window", minimum=0)
        _require_int(self.total_frames, "total_frames", minimum=1, maximum=MAX_FRAME_OFFSET)
        _require_int(self.wav_bytes, "wav_bytes", minimum=1)
        expected = WAV_HEADER_BYTES + self.total_frames * self.channels * (self.bits // 8)
        if self.wav_bytes != expected:
            raise ChainError(
                f"wav_bytes is {self.wav_bytes}, but {self.total_frames} frames of "
                f"{self.channels} channel(s) at {self.bits}-bit make {expected}"
            )
        if not _is_sha256(self.wav_sha256):
            raise ChainError("wav_sha256 must be 64 lowercase hex digits")
        slices = tuple(self.slices)
        object.__setattr__(self, "slices", slices)
        if not 1 <= len(slices) <= MAX_SLICES:
            raise ChainError(f"a chain holds 1 to {MAX_SLICES} slices, got {len(slices)}")
        seen: set[str] = set()
        cursor = 0
        for position, entry in enumerate(slices):
            if not isinstance(entry, ChainSlice):
                raise ChainError("slices must be ChainSlice objects")
            if entry.index != position:
                raise ChainError(f"slice indexes must run 0..n-1, got {entry.index} at {position}")
            if entry.start != cursor:
                raise ChainError(
                    f"slice {position} starts at {entry.start}, expected {cursor} "
                    f"(previous end plus {self.guard_frames} guard frames)"
                )
            if entry.source.hit_id in seen:
                raise ChainError(f"duplicate hit_id {entry.source.hit_id!r}")
            seen.add(entry.source.hit_id)
            cursor = entry.end + self.guard_frames
        if slices[-1].end != self.total_frames:
            raise ChainError(
                f"last slice ends at {slices[-1].end}, total_frames is {self.total_frames}"
            )

    @property
    def slice_count(self) -> int:
        return len(self.slices)

    def to_json(self) -> dict[str, Any]:
        return {
            "bits": self.bits,
            "channels": self.channels,
            "guard_frames": self.guard_frames,
            "sample_rate": self.sample_rate,
            "schema": MANIFEST_SCHEMA,
            "slices": [entry.to_json() for entry in self.slices],
            "total_frames": self.total_frames,
            "version": MANIFEST_VERSION,
            "wav_bytes": self.wav_bytes,
            "wav_sha256": self.wav_sha256,
            "zero_cross_window": self.zero_cross_window,
        }

    @classmethod
    def from_json(cls, raw: object) -> ChainManifest:
        data = _exact_object(
            raw,
            "chain manifest",
            {
                "bits",
                "channels",
                "guard_frames",
                "sample_rate",
                "schema",
                "slices",
                "total_frames",
                "version",
                "wav_bytes",
                "wav_sha256",
                "zero_cross_window",
            },
        )
        if data["schema"] != MANIFEST_SCHEMA:
            raise ChainError(f"not a {MANIFEST_SCHEMA} manifest")
        if data["version"] != MANIFEST_VERSION or isinstance(data["version"], bool):
            raise ChainError(f"unsupported manifest version {data['version']!r}")
        if not isinstance(data["slices"], list):
            raise ChainError("slices must be a list")
        return cls(
            sample_rate=data["sample_rate"],
            channels=data["channels"],
            bits=data["bits"],
            guard_frames=data["guard_frames"],
            zero_cross_window=data["zero_cross_window"],
            total_frames=data["total_frames"],
            wav_bytes=data["wav_bytes"],
            wav_sha256=data["wav_sha256"],
            slices=tuple(ChainSlice.from_json(item) for item in data["slices"]),
        )

    def canonical_bytes(self) -> bytes:
        """UTF-8 canonical JSON: sorted keys, compact separators, ASCII only."""

        return json.dumps(
            self.to_json(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")

    @classmethod
    def from_canonical_bytes(cls, blob: bytes) -> ChainManifest:
        try:
            raw = json.loads(blob.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ChainError(f"manifest is not valid JSON: {exc}") from exc
        return cls.from_json(raw)

    def manifest_id(self) -> str:
        """``sha256`` of the canonical JSON."""

        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class ChainHit:
    """Input to the builder: one hit's PCM plus metadata for the manifest.

    ``pcm`` is integer PCM with shape ``(frames, channels)`` (or ``(frames,)``
    for mono). ``loop_offset`` is a frame offset into ``pcm`` as supplied,
    before any zero-crossing trim.
    """

    hit_id: str
    pcm: np.ndarray
    source_path: str | None = None
    source_sha256: str | None = None
    role: str | None = None
    loop_offset: int | None = None


@dataclass(frozen=True)
class Chain:
    """A built chain: WAV bytes and the manifest that describes them."""

    wav: bytes
    manifest: ChainManifest


def build_chain(
    hits: Sequence[ChainHit],
    *,
    sample_rate: int = TARGET_RATE,
    bits: int = 16,
    guard_frames: int = 0,
    zero_cross_window: int = 0,
) -> Chain:
    """Concatenate ``hits`` into one WAV and describe it.

    ``guard_frames`` inserts that many silent frames between consecutive hits
    (not after the last). ``zero_cross_window`` of ``N > 0`` moves each hit's
    start forward, and its end backward, to the nearest zero crossing within
    ``N`` frames of that edge, so slice boundaries land near silence. A zero
    crossing is a frame whose channel mean is zero, or whose channel mean has
    the opposite sign to the frame before it. An edge with no crossing in
    range is left untouched. At least one frame always remains. The output
    depends only on the inputs: equal inputs give equal bytes.
    """

    _require_int(sample_rate, "sample_rate", minimum=1)
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _PCM_LIMITS:
        raise ChainError("bits must be 16 or 24")
    _require_int(guard_frames, "guard_frames", minimum=0)
    _require_int(zero_cross_window, "zero_cross_window", minimum=0)
    hits = tuple(hits)
    if not 1 <= len(hits) <= MAX_SLICES:
        raise ChainError(f"a chain holds 1 to {MAX_SLICES} hits, got {len(hits)}")
    ids = [hit.hit_id for hit in hits if isinstance(hit, ChainHit)]
    if len(ids) != len(hits):
        raise ChainError("hits must be ChainHit objects")
    for hit_id in ids:
        _require_text(hit_id, "hit_id")
    if len(set(ids)) != len(ids):
        raise ChainError("hit_id values must be unique")

    prepared = [_prepare(hit, bits) for hit in hits]
    channels = {pcm.shape[1] for pcm, *_ in prepared}
    if len(channels) != 1:
        raise ChainError("all hits must have the same channel count")
    channel_count = channels.pop()

    parts: list[np.ndarray] = []
    slices: list[ChainSlice] = []
    cursor = 0
    guard = np.zeros((guard_frames, channel_count), dtype=np.int32)
    for position, (hit, (pcm, source_frames)) in enumerate(zip(hits, prepared)):
        head, tail = _zero_cross_trim(pcm, zero_cross_window)
        kept = pcm[head : source_frames - tail]
        loop = None
        if hit.loop_offset is not None:
            _require_int(hit.loop_offset, f"{hit.hit_id}: loop_offset", minimum=0)
            if not head <= hit.loop_offset < source_frames - tail:
                raise ChainError(
                    f"{hit.hit_id}: loop_offset {hit.loop_offset} is outside the "
                    f"kept frames [{head}, {source_frames - tail})"
                )
            loop = cursor + hit.loop_offset - head
        if position:
            parts.append(guard)
        parts.append(kept)
        source = SourceHit(
            hit_id=hit.hit_id,
            source_path=hit.source_path,
            source_sha256=hit.source_sha256,
            role=hit.role,
            source_frames=source_frames,
            trim_head=head,
            trim_tail=tail,
            pcm_sha256=_pcm_digest(kept, bits),
        )
        end = cursor + kept.shape[0]
        slices.append(
            ChainSlice(index=position, start=cursor, end=end, loop=loop, source=source)
        )
        cursor = end + guard_frames
    total = slices[-1].end
    if total > MAX_FRAME_OFFSET:
        raise ChainError(f"chain is {total} frames; markers store u32 offsets")

    pcm = np.concatenate(parts, axis=0)
    wav = encode_wav(pcm, sample_rate, bits)
    manifest = ChainManifest(
        sample_rate=sample_rate,
        channels=channel_count,
        bits=bits,
        guard_frames=guard_frames,
        zero_cross_window=zero_cross_window,
        total_frames=total,
        wav_bytes=len(wav),
        wav_sha256=hashlib.sha256(wav).hexdigest(),
        slices=tuple(slices),
    )
    return Chain(wav=wav, manifest=manifest)


def write_chain(chain: Chain, wav_path: Path) -> Path:
    """Write the WAV and ``<name>.chain.json`` next to it.

    Returns the manifest path. Refuses to write through a symlink or over a
    non-file. This touches no Octatrack project or marker file.
    """

    wav_path = Path(wav_path)
    manifest_path = wav_path.with_name(wav_path.stem + ".chain.json")
    for path in (wav_path, manifest_path):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ChainError(f"refusing to write through {path.name}")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(chain.wav)
    manifest_path.write_bytes(chain.manifest.canonical_bytes() + b"\n")
    return manifest_path


def _prepare(hit: ChainHit, bits: int) -> tuple[np.ndarray, int]:
    pcm = np.asarray(hit.pcm)
    if pcm.ndim == 1:
        pcm = pcm.reshape(-1, 1)
    if pcm.ndim != 2:
        raise ChainError(f"{hit.hit_id}: pcm must have shape (frames, channels)")
    if pcm.dtype.kind not in "iu" or pcm.dtype.itemsize > 4:
        raise ChainError(f"{hit.hit_id}: pcm must be integer PCM, got {pcm.dtype}")
    if pcm.shape[0] < 1:
        raise ChainError(f"{hit.hit_id}: pcm has no frames")
    if pcm.shape[1] not in (1, 2):
        raise ChainError(f"{hit.hit_id}: pcm must have 1 or 2 channels")
    low, high = _PCM_LIMITS[bits]
    if int(pcm.min()) < low or int(pcm.max()) > high:
        raise ChainError(f"{hit.hit_id}: samples exceed the {bits}-bit range")
    return pcm.astype(np.int32), int(pcm.shape[0])


def _zero_cross_trim(pcm: np.ndarray, window: int) -> tuple[int, int]:
    """Return ``(head, tail)`` frames to drop to reach zero crossings."""

    if window == 0 or pcm.shape[0] < 2:
        return 0, 0
    mean = pcm.astype(np.int64).sum(axis=1)
    frames = mean.shape[0]

    def crossing(i: int) -> bool:
        return bool(mean[i] == 0 or (i > 0 and mean[i - 1] * mean[i] < 0))

    head = 0
    for i in range(min(window + 1, frames - 1)):
        if crossing(i):
            head = i
            break
    tail = 0
    for drop in range(0, window + 1):
        last = frames - 1 - drop
        if last < head:
            break
        if crossing(last):
            tail = drop
            break
    return head, tail


def _pcm_digest(pcm: np.ndarray, bits: int) -> str:
    dtype = "<i2" if bits == 16 else "<i4"
    return hashlib.sha256(np.ascontiguousarray(pcm, dtype=dtype).tobytes()).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ChainError(f"{name} must be a non-empty string")


def _require_int(
    value: object, name: str, *, minimum: int, maximum: int | None = None
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ChainError(f"{name} must be an integer")
    if value < minimum:
        raise ChainError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ChainError(f"{name} must be at most {maximum}, got {value}")


def _exact_object(raw: object, what: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(raw, dict):
        raise ChainError(f"{what} must be a JSON object")
    missing = keys - set(raw)
    extra = set(raw) - keys
    if missing:
        raise ChainError(f"{what} missing {sorted(missing)}")
    if extra:
        raise ChainError(f"{what} has unknown fields {sorted(extra)}")
    return raw
