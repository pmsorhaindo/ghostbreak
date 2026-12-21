"""Slice-chain WAV builder and manifest, on synthetic kits only (#106 F3-B)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import struct
import wave

import numpy as np
import pytest

from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.chain import (
    MAX_SLICES,
    SLICE_GRID_COUNTS,
    Chain,
    ChainError,
    ChainHit,
    ChainManifest,
    build_chain,
    write_chain,
)


def tone(frames: int, amplitude: int, *, period: int = 20, channels: int = 1) -> np.ndarray:
    """A sine burst that starts at a non-zero value so edges are not crossings."""

    phase = np.arange(frames) * (2 * np.pi / period) + 0.5
    mono = np.round(np.sin(phase) * amplitude).astype(np.int16)
    return np.repeat(mono.reshape(-1, 1), channels, axis=1)


def kit(lengths: list[int], *, channels: int = 1) -> list[ChainHit]:
    return [
        ChainHit(
            hit_id=f"hit{i:02d}",
            pcm=tone(frames, 1000 + 100 * i, channels=channels),
            source_path=f"kit/hit{i:02d}.wav",
            source_sha256=hashlib.sha256(f"hit{i}".encode()).hexdigest(),
            role=("kick", "snare", "hat")[i % 3],
        )
        for i, frames in enumerate(lengths)
    ]


def shift_slice(entry: dict, by: int) -> None:
    entry["start"] += by
    entry["end"] += by
    if entry["loop"] is not None:
        entry["loop"] += by


def set_total_frames(data: dict, total: int) -> None:
    data["total_frames"] = total
    data["wav_bytes"] = 44 + total * data["channels"] * data["bits"] // 8


def decode(chain: Chain) -> tuple[np.ndarray, int, int, int]:
    with wave.open(io.BytesIO(chain.wav), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    else:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        data = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = np.where(data & 0x800000, data - 0x1000000, data)
    return data.reshape(-1, channels), rate, width * 8, channels


class TestWavFraming:
    def test_header_and_sizes(self) -> None:
        chain = build_chain(kit([100, 250, 64]))
        wav = chain.wav
        assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
        assert struct.unpack("<I", wav[4:8])[0] == len(wav) - 8
        assert wav[12:16] == b"fmt "
        tag, channels, rate, byte_rate, block, bits = struct.unpack("<HHIIHH", wav[20:36])
        assert (tag, channels, rate, bits) == (1, 1, 44100, 16)
        assert block == 2 and byte_rate == 44100 * 2
        assert wav[36:40] == b"data"
        assert struct.unpack("<I", wav[40:44])[0] == 414 * 2
        assert len(wav) == 44 + 414 * 2
        m = chain.manifest
        assert m.total_frames == 414
        assert m.wav_bytes == len(wav)
        assert m.wav_sha256 == hashlib.sha256(wav).hexdigest()

    @pytest.mark.parametrize(("bits", "channels", "frames"), [(16, 1, 7), (24, 1, 7), (24, 2, 5)])
    def test_wav_size_matches_geometry_for_odd_frame_counts(self, bits, channels, frames) -> None:
        pcm = np.ones((frames, channels), dtype=np.int32)
        chain = build_chain([ChainHit("a", pcm)], bits=bits)
        assert len(chain.wav) == 44 + frames * channels * bits // 8

    def test_stereo_24_bit_at_custom_rate(self) -> None:
        hits = [
            ChainHit("a", (tone(50, 400000, channels=2).astype(np.int32) * 8)),
            ChainHit("b", np.full((30, 2), -8388608, dtype=np.int32)),
        ]
        chain = build_chain(hits, sample_rate=48000, bits=24, guard_frames=4)
        data, rate, bits, channels = decode(chain)
        assert (rate, bits, channels) == (48000, 24, 2)
        assert data.shape == (50 + 4 + 30, 2)
        np.testing.assert_array_equal(data[:50], hits[0].pcm)
        np.testing.assert_array_equal(data[54:], hits[1].pcm)
        assert chain.manifest.channels == 2 and chain.manifest.bits == 24
        assert len(chain.wav) == 44 + data.size * 3

    def test_wav_reads_back_through_importer_reader(self, tmp_path) -> None:
        chain = build_chain(kit([40, 60]), guard_frames=8)
        path = tmp_path / "chain.wav"
        path.write_bytes(chain.wav)
        audio = read_audio(path)
        assert audio.info.frames == chain.manifest.total_frames == 108
        assert audio.info.sample_rate == 44100 and audio.info.bits == 16


class TestSliceOffsets:
    def test_back_to_back_offsets_and_audio(self) -> None:
        hits = kit([100, 250, 64])
        chain = build_chain(hits)
        spans = [(s.start, s.end) for s in chain.manifest.slices]
        assert spans == [(0, 100), (100, 350), (350, 414)]
        data, *_ = decode(chain)
        for entry, hit in zip(chain.manifest.slices, hits):
            np.testing.assert_array_equal(data[entry.start : entry.end], hit.pcm)

    def test_guard_frames_are_silent_and_exact(self) -> None:
        hits = kit([100, 250, 64])
        chain = build_chain(hits, guard_frames=32)
        spans = [(s.start, s.end) for s in chain.manifest.slices]
        assert spans == [(0, 100), (132, 382), (414, 478)]
        assert chain.manifest.total_frames == 478
        data, *_ = decode(chain)
        assert data.shape[0] == 478
        assert not data[100:132].any() and not data[382:414].any()
        np.testing.assert_array_equal(data[132:382], hits[1].pcm)

    def test_no_trailing_guard(self) -> None:
        chain = build_chain(kit([10]), guard_frames=50)
        assert chain.manifest.total_frames == 10
        assert chain.manifest.slices[0].end == 10

    def test_full_chain_of_64_slices(self) -> None:
        lengths = [10 + i for i in range(MAX_SLICES)]
        chain = build_chain(kit(lengths), guard_frames=2)
        slices = chain.manifest.slices
        assert chain.manifest.slice_count == 64
        cursor = 0
        for i, entry in enumerate(slices):
            assert (entry.index, entry.start, entry.frames) == (i, cursor, lengths[i])
            cursor = entry.end + 2
        assert slices[-1].end == sum(lengths) + 2 * 63
        assert decode(chain)[0].shape[0] == slices[-1].end

    def test_single_hit(self) -> None:
        chain = build_chain(kit([7]))
        assert [(s.start, s.end) for s in chain.manifest.slices] == [(0, 7)]

    def test_grid_counts_are_the_manual_list(self) -> None:
        assert SLICE_GRID_COUNTS == (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
        assert max(SLICE_GRID_COUNTS) == MAX_SLICES == 64

    def test_one_dimensional_mono_pcm(self) -> None:
        pcm = tone(30, 500)[:, 0]
        chain = build_chain([ChainHit("m", pcm)])
        assert chain.manifest.channels == 1
        np.testing.assert_array_equal(decode(chain)[0][:, 0], pcm)


class TestLoopPoints:
    def test_loop_is_absolute_frame(self) -> None:
        hits = kit([100, 250])
        hits[1] = ChainHit("hit01", hits[1].pcm, loop_offset=40)
        chain = build_chain(hits, guard_frames=10)
        first, second = chain.manifest.slices
        assert first.loop is None
        assert second.start == 110 and second.loop == 150

    def test_loop_at_first_frame_and_last_frame(self) -> None:
        pcm = tone(20, 500)
        chain = build_chain(
            [ChainHit("a", pcm, loop_offset=0), ChainHit("b", pcm, loop_offset=19)]
        )
        a, b = chain.manifest.slices
        assert a.loop == 0 and b.loop == 39

    def test_loop_offset_must_be_inside_hit(self) -> None:
        pcm = tone(20, 500)
        for offset in (20, 21, -1):
            with pytest.raises(ChainError, match="loop_offset"):
                build_chain([ChainHit("a", pcm, loop_offset=offset)])
        with pytest.raises(ChainError, match="integer"):
            build_chain([ChainHit("a", pcm, loop_offset=True)])  # type: ignore[arg-type]


class TestZeroCrossing:
    def square_with_crossings(self) -> np.ndarray:
        # Positive run of 5, negative run of 5, ... Crossings at 0? no: first
        # sample is +. Sign changes at frames 5, 10, 15, 20, 25.
        values = np.array(([100] * 5 + [-100] * 5) * 3, dtype=np.int16)
        return values.reshape(-1, 1)

    def test_off_by_default(self) -> None:
        pcm = self.square_with_crossings()
        chain = build_chain([ChainHit("x", pcm)])
        entry = chain.manifest.slices[0]
        assert (entry.start, entry.end) == (0, 30)
        assert (entry.source.trim_head, entry.source.trim_tail) == (0, 0)

    def test_edges_move_to_nearest_crossing_inside_window(self) -> None:
        pcm = self.square_with_crossings()
        chain = build_chain([ChainHit("x", pcm)], zero_cross_window=8)
        entry = chain.manifest.slices[0]
        assert entry.source.trim_head == 5
        # Frame 29 is mid-run; the last frame that is a sign change is 25.
        assert entry.source.trim_tail == 4
        assert (entry.start, entry.end) == (0, 21)
        data, *_ = decode(chain)
        np.testing.assert_array_equal(data, pcm[5:26])
        assert entry.source.source_frames == 30

    def test_window_too_small_leaves_edges_alone(self) -> None:
        pcm = self.square_with_crossings()
        chain = build_chain([ChainHit("x", pcm)], zero_cross_window=3)
        entry = chain.manifest.slices[0]
        assert (entry.source.trim_head, entry.source.trim_tail) == (0, 0)
        assert entry.frames == 30

    def test_exact_zero_sample_counts(self) -> None:
        pcm = np.array([5, 4, 0, 3, 9, 9, 0, 7], dtype=np.int16).reshape(-1, 1)
        chain = build_chain([ChainHit("x", pcm)], zero_cross_window=4)
        entry = chain.manifest.slices[0]
        assert entry.source.trim_head == 2
        assert entry.source.trim_tail == 1
        np.testing.assert_array_equal(decode(chain)[0][:, 0], pcm[2:7, 0])

    def test_never_removes_every_frame(self) -> None:
        pcm = np.array([3, 3, 3, 3], dtype=np.int16).reshape(-1, 1)
        chain = build_chain([ChainHit("x", pcm)], zero_cross_window=100)
        assert chain.manifest.slices[0].frames == 4
        flip = np.array([3, -3], dtype=np.int16).reshape(-1, 1)
        chain = build_chain([ChainHit("x", flip)], zero_cross_window=100)
        assert chain.manifest.slices[0].frames >= 1

    def test_stereo_uses_channel_mean(self) -> None:
        left = np.array([10, 10, -10, -10, -10, 10], dtype=np.int16)
        pcm = np.column_stack((left, left // 2))
        chain = build_chain([ChainHit("x", pcm)], zero_cross_window=4)
        entry = chain.manifest.slices[0]
        assert entry.source.trim_head == 2
        assert entry.source.trim_tail == 0

    def test_trimmed_offsets_feed_the_layout_and_loop(self) -> None:
        pcm = self.square_with_crossings()
        hits = [ChainHit("a", pcm, loop_offset=12), ChainHit("b", pcm)]
        chain = build_chain(hits, guard_frames=3, zero_cross_window=8)
        a, b = chain.manifest.slices
        assert (a.start, a.end) == (0, 21)
        assert a.loop == 12 - 5
        assert (b.start, b.end) == (24, 45)
        assert chain.manifest.zero_cross_window == 8

    def test_loop_inside_trimmed_region_is_rejected(self) -> None:
        pcm = self.square_with_crossings()
        with pytest.raises(ChainError, match="loop_offset"):
            build_chain([ChainHit("a", pcm, loop_offset=2)], zero_cross_window=8)


class TestDeterminism:
    def test_same_inputs_same_bytes(self) -> None:
        one = build_chain(kit([100, 250, 64]), guard_frames=16, zero_cross_window=6)
        two = build_chain(kit([100, 250, 64]), guard_frames=16, zero_cross_window=6)
        assert one.wav == two.wav
        assert one.manifest.canonical_bytes() == two.manifest.canonical_bytes()
        assert one.manifest.manifest_id() == two.manifest.manifest_id()

    def test_integer_dtype_does_not_change_output(self) -> None:
        hits16 = kit([40, 50])
        hits32 = [
            ChainHit(h.hit_id, h.pcm.astype(np.int32), h.source_path, h.source_sha256, h.role)
            for h in hits16
        ]
        assert build_chain(hits16).wav == build_chain(hits32).wav
        assert (
            build_chain(hits16).manifest.canonical_bytes()
            == build_chain(hits32).manifest.canonical_bytes()
        )

    def test_does_not_mutate_inputs(self) -> None:
        hits = kit([40, 50])
        before = [h.pcm.copy() for h in hits]
        build_chain(hits, guard_frames=5, zero_cross_window=6)
        for hit, original in zip(hits, before):
            np.testing.assert_array_equal(hit.pcm, original)

    def test_order_matters(self) -> None:
        hits = kit([40, 50])
        forward = build_chain(hits)
        backward = build_chain(list(reversed(hits)))
        assert forward.wav != backward.wav
        assert forward.manifest.slices[0].source.hit_id == "hit00"
        assert backward.manifest.slices[0].source.hit_id == "hit01"


class TestManifestSerialisation:
    def manifest(self) -> ChainManifest:
        hits = kit([100, 250, 64])
        hits[2] = ChainHit(
            "hit02", hits[2].pcm, loop_offset=5, role=None, source_path=None
        )
        return build_chain(hits, guard_frames=16, zero_cross_window=4).manifest

    def test_round_trip_through_canonical_bytes(self) -> None:
        manifest = self.manifest()
        again = ChainManifest.from_canonical_bytes(manifest.canonical_bytes())
        assert again == manifest
        assert again.canonical_bytes() == manifest.canonical_bytes()

    def test_round_trip_through_json_object(self) -> None:
        manifest = self.manifest()
        assert ChainManifest.from_json(json.loads(json.dumps(manifest.to_json()))) == manifest

    def test_canonical_form(self) -> None:
        blob = self.manifest().canonical_bytes()
        text = blob.decode("ascii")
        assert " " not in text and "\n" not in text
        parsed = json.loads(text)
        assert text == json.dumps(
            parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        assert parsed["schema"] == "ghostbreak.slice-chain" and parsed["version"] == 1
        assert list(parsed) == sorted(parsed)

    def test_records_offsets_loops_and_source_metadata(self) -> None:
        parsed = json.loads(self.manifest().canonical_bytes())
        first, _, third = parsed["slices"]
        assert {"index", "start", "end", "loop", "source"} <= set(first)
        assert first["loop"] is None and third["loop"] is not None
        assert first["source"]["role"] == "kick"
        assert first["source"]["source_path"] == "kit/hit00.wav"
        assert first["source"]["source_sha256"] == hashlib.sha256(b"hit0").hexdigest()
        assert third["source"]["role"] is None and third["source"]["source_path"] is None
        assert len(first["source"]["pcm_sha256"]) == 64

    def test_pcm_digest_covers_the_slice_audio(self) -> None:
        hits = kit([40])
        chain = build_chain(hits)
        expected = hashlib.sha256(hits[0].pcm.astype("<i2").tobytes()).hexdigest()
        assert chain.manifest.slices[0].source.pcm_sha256 == expected

    def test_manifest_id_changes_with_content(self) -> None:
        a = build_chain(kit([40, 50])).manifest
        b = build_chain(kit([40, 51])).manifest
        assert a.manifest_id() != b.manifest_id()

    def test_ascii_escaping_of_unicode_ids(self) -> None:
        hit = ChainHit("kick-\u00e9", tone(10, 300), source_path="d\u00f6rp/k.wav")
        manifest = build_chain([hit]).manifest
        blob = manifest.canonical_bytes()
        assert blob.isascii()
        assert ChainManifest.from_canonical_bytes(blob) == manifest

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda d: d.update(schema="other"), "slice-chain"),
            (lambda d: d.update(version=2), "version"),
            (lambda d: d.update(version=True), "version"),
            (lambda d: d.update(extra=1), "unknown"),
            (lambda d: d.pop("wav_sha256"), "missing"),
            (lambda d: d.update(slices={}), "list"),
            (lambda d: d.update(slices=[]), "1 to 64"),
            (lambda d: set_total_frames(d, d["total_frames"] + 1), "total_frames"),
            (lambda d: d.update(bits=32), "bits"),
            (lambda d: d.update(bits=16.0), "bits"),
            (lambda d: d.update(wav_bytes=d["wav_bytes"] + 1), "wav_bytes"),
            (lambda d: d.update(channels=3), "channels"),
            (lambda d: d.update(wav_sha256="XYZ"), "wav_sha256"),
            (lambda d: shift_slice(d["slices"][1], 1), "starts at"),
            (lambda d: d["slices"][1].update(index=5), "indexes"),
            (lambda d: d["slices"][0].update(end=d["slices"][0]["end"] + 1), "length"),
            (lambda d: d["slices"][0].update(loop=10**6), "loop"),
            (lambda d: d["slices"][1]["source"].update(hit_id="hit00"), "duplicate"),
            (lambda d: d["slices"][0]["source"].update(pcm_sha256="0"), "pcm_sha256"),
            (lambda d: d["slices"][0]["source"].update(trim_head=999), "trims"),
            (lambda d: d["slices"][0].pop("loop"), "missing"),
            (lambda d: d["slices"][0]["source"].update(source_sha256="abc"), "source_sha256"),
        ],
    )
    def test_invalid_manifests_are_rejected(self, mutate, message) -> None:
        data = copy.deepcopy(json.loads(self.manifest().canonical_bytes()))
        mutate(data)
        with pytest.raises(ChainError, match=message):
            ChainManifest.from_json(data)

    def test_non_object_and_bad_bytes(self) -> None:
        with pytest.raises(ChainError, match="object"):
            ChainManifest.from_json([])
        with pytest.raises(ChainError, match="not valid JSON"):
            ChainManifest.from_canonical_bytes(b"{nope")
        with pytest.raises(ChainError, match="not valid JSON"):
            ChainManifest.from_canonical_bytes(b"\xff\xfe")

    def test_more_than_64_slices_in_a_manifest_is_rejected(self) -> None:
        data = json.loads(build_chain(kit([5] * 64)).manifest.canonical_bytes())
        extra = copy.deepcopy(data["slices"][-1])
        extra["index"] = 64
        extra["start"] = extra["end"]
        extra["end"] += 5
        extra["source"]["hit_id"] = "overflow"
        data["slices"].append(extra)
        set_total_frames(data, extra["end"])
        with pytest.raises(ChainError, match="1 to 64"):
            ChainManifest.from_json(data)


class TestBuildValidation:
    def test_slice_limit(self) -> None:
        build_chain(kit([4] * 64))
        with pytest.raises(ChainError, match="1 to 64"):
            build_chain(kit([4] * 65))
        with pytest.raises(ChainError, match="1 to 64"):
            build_chain([])

    def test_hit_ids(self) -> None:
        pcm = tone(10, 100)
        with pytest.raises(ChainError, match="unique"):
            build_chain([ChainHit("a", pcm), ChainHit("a", pcm)])
        with pytest.raises(ChainError, match="hit_id"):
            build_chain([ChainHit("", pcm)])
        with pytest.raises(ChainError, match="hit_id"):
            build_chain([ChainHit(3, pcm)])  # type: ignore[arg-type]

    def test_hits_must_be_chain_hits(self) -> None:
        with pytest.raises(ChainError, match="ChainHit"):
            build_chain([tone(10, 100)])  # type: ignore[list-item]

    def test_pcm_shape_and_dtype(self) -> None:
        with pytest.raises(ChainError, match="integer PCM"):
            build_chain([ChainHit("a", np.zeros((10, 1), dtype=np.float32))])
        with pytest.raises(ChainError, match="integer PCM"):
            build_chain([ChainHit("a", np.zeros((10, 1), dtype=np.int64))])
        with pytest.raises(ChainError, match="no frames"):
            build_chain([ChainHit("a", np.zeros((0, 1), dtype=np.int16))])
        with pytest.raises(ChainError, match="1 or 2 channels"):
            build_chain([ChainHit("a", np.zeros((10, 3), dtype=np.int16))])
        with pytest.raises(ChainError, match="shape"):
            build_chain([ChainHit("a", np.zeros((2, 2, 2), dtype=np.int16))])

    def test_mixed_channel_counts(self) -> None:
        mono, stereo = tone(10, 100), tone(10, 100, channels=2)
        with pytest.raises(ChainError, match="same channel count"):
            build_chain([ChainHit("a", mono), ChainHit("b", stereo)])

    def test_sample_range_per_bit_depth(self) -> None:
        loud = np.array([[40000], [1]], dtype=np.int32)
        with pytest.raises(ChainError, match="16-bit range"):
            build_chain([ChainHit("a", loud)], bits=16)
        build_chain([ChainHit("a", loud)], bits=24)
        edge = np.array([[8388607], [-8388608]], dtype=np.int32)
        build_chain([ChainHit("a", edge)], bits=24)
        with pytest.raises(ChainError, match="24-bit range"):
            build_chain([ChainHit("a", np.array([[8388608]], dtype=np.int32))], bits=24)
        with pytest.raises(ChainError, match="16-bit range"):
            build_chain([ChainHit("a", np.array([[-32769]], dtype=np.int32))], bits=16)

    @pytest.mark.parametrize("bits", [8, 32, 0, True, 16.0, 24.0, np.int64(16)])
    def test_bad_bits(self, bits) -> None:
        with pytest.raises(ChainError, match="bits"):
            build_chain(kit([4]), bits=bits)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"guard_frames": -1}, "guard_frames"),
            ({"guard_frames": 1.5}, "guard_frames"),
            ({"guard_frames": True}, "guard_frames"),
            ({"zero_cross_window": -1}, "zero_cross_window"),
            ({"zero_cross_window": "4"}, "zero_cross_window"),
            ({"sample_rate": 0}, "sample_rate"),
            ({"sample_rate": 44100.0}, "sample_rate"),
        ],
    )
    def test_bad_numeric_options(self, kwargs, message) -> None:
        with pytest.raises(ChainError, match=message):
            build_chain(kit([4]), **kwargs)

    def test_bad_source_sha256(self) -> None:
        hit = ChainHit("a", tone(10, 100), source_sha256="not-hex")
        with pytest.raises(ChainError, match="source_sha256"):
            build_chain([hit])

    def test_chain_error_is_a_value_error(self) -> None:
        assert issubclass(ChainError, ValueError)


class TestWriteChain:
    def test_writes_wav_and_manifest_only(self, tmp_path) -> None:
        chain = build_chain(kit([40, 60]), guard_frames=8)
        out = tmp_path / "nested" / "break01.wav"
        manifest_path = write_chain(chain, out)
        assert manifest_path == tmp_path / "nested" / "break01.chain.json"
        assert out.read_bytes() == chain.wav
        assert manifest_path.read_bytes() == chain.manifest.canonical_bytes() + b"\n"
        assert sorted(p.name for p in out.parent.iterdir()) == [
            "break01.chain.json",
            "break01.wav",
        ]
        reloaded = ChainManifest.from_canonical_bytes(manifest_path.read_bytes())
        assert reloaded == chain.manifest
        assert reloaded.wav_sha256 == hashlib.sha256(out.read_bytes()).hexdigest()

    def test_never_creates_marker_or_ot_files(self, tmp_path) -> None:
        write_chain(build_chain(kit([10, 10])), tmp_path / "c.wav")
        names = {p.name for p in tmp_path.rglob("*")}
        assert not any(n.endswith((".work", ".ot", ".strd")) for n in names)

    def test_refuses_symlink_targets(self, tmp_path) -> None:
        chain = build_chain(kit([10]))
        target = tmp_path / "real.wav"
        target.write_bytes(b"keep")
        link = tmp_path / "link.wav"
        link.symlink_to(target)
        with pytest.raises(ChainError, match="refusing"):
            write_chain(chain, link)
        assert target.read_bytes() == b"keep"

    def test_refuses_directory_targets(self, tmp_path) -> None:
        (tmp_path / "dir.wav").mkdir()
        with pytest.raises(ChainError, match="refusing"):
            write_chain(build_chain(kit([10])), tmp_path / "dir.wav")
