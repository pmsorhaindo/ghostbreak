"""Pool import: byte-exact copies, levels, length, paths, and safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples.audio import (
    AudioData,
    AudioInfo,
    UnsupportedAudio,
    _extended_80,
    _read_extended,
    encode_aiff,
    read_audio,
)
from ghostbreak.samples.convert import TRUE_PEAK_CEILING, convert_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.resample import TARGET_RATE, output_frame_count

from audio_factory import sha256, sine, write_float32_wav, write_pcm_wav


def _pool(tmp_path: Path) -> Path:
    return tmp_path / "set" / "AUDIO"


def test_extensible_44100_pcm_is_repacked_as_plain_wav(tmp_path: Path) -> None:
    source = tmp_path / "rim.wav"
    samples = (np.array([0.25, -0.25, 0.0]) * 32767).astype(np.int16)
    source.write_bytes(_extensible_pcm_wav(samples, 44100))
    before = source.read_bytes()
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sample.byte_copied is False
    assert sample.dither_applied is False
    assert sample.gain == 1.0
    assert source.read_bytes() == before
    copied = sample.pool_path.read_bytes()
    assert copied != before
    fmt = copied.find(b"fmt ")
    assert int.from_bytes(copied[fmt + 8 : fmt + 10], "little") == 1
    decoded = np.rint(read_audio(sample.pool_path).samples[:, 0] * 32768.0)
    assert np.array_equal(decoded.astype(np.int16), samples)


def _extensible_pcm_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """16-bit mono WAVE_FORMAT_EXTENSIBLE, the header some DAWs write."""

    import struct

    channels = 1
    bits = 16
    block = channels * bits // 8
    guid = bytes.fromhex("0100000000001000800000aa00389b71")
    fmt = struct.pack(
        "<HHIIHHHHI",
        0xFFFE,
        channels,
        sample_rate,
        sample_rate * block,
        block,
        bits,
        22,
        bits,
        0,
    ) + guid
    data = np.ascontiguousarray(samples, dtype="<i2").tobytes()
    def chunk(ident: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if len(payload) & 1 else b""
        return ident + struct.pack("<I", len(payload)) + payload + pad

    body = b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"data", data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_44100_16bit_wav_is_a_byte_exact_copy(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    pcm = (sine(44100, 120, 0.05, 0.4) * 32767).astype(np.int16)
    write_pcm_wav(source, pcm, 44100)
    before = source.read_bytes()
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sample.byte_copied is True
    assert sample.dither_applied is False
    assert sample.gain == 1.0
    assert sample.pool_path.read_bytes() == before
    assert sha256(source) == result.manifest[0].sha256


def test_44100_24bit_stereo_wav_is_a_byte_exact_copy(tmp_path: Path) -> None:
    source = tmp_path / "snare.wav"
    left = sine(44100, 180, 0.04, 0.3)
    stereo = np.column_stack((left[:, 0], -0.5 * left[:, 0]))
    pcm = np.round(stereo * 8388607).astype(np.int32)
    write_pcm_wav(source, pcm, 44100)
    before = source.read_bytes()
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sample.byte_copied is True
    assert sample.channels == 2
    assert sample.bit_depth == 24
    assert sample.pool_path.read_bytes() == before
    assert sha256(source) == result.manifest[0].sha256
    assert sample.source_sha256 == result.manifest[0].sha256


def test_44100_16bit_aiff_is_a_byte_exact_copy(tmp_path: Path) -> None:
    pcm = np.array([[16384], [-16384], [0]], dtype=np.int32)
    # encode_aiff expects values already in integer units. Use int16 via a
    # 16-bit encoder path: pass int32 codes in the 16-bit range.
    payload = encode_aiff(pcm.astype(np.int32), 44100, 16)
    source = tmp_path / "hat.aiff"
    source.write_bytes(payload)
    decoded = read_audio(source)
    assert decoded.info.sample_rate == 44100
    assert decoded.samples[0, 0] == pytest.approx(16384 / 32768)
    result = import_samples([source], _pool(tmp_path))
    assert result.samples[0].byte_copied is True
    assert result.samples[0].pool_path.read_bytes() == payload
    assert result.samples[0].project_path == "../AUDIO/hat.aiff"


def test_resample_keeps_level_length_and_channel_count(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    tone = sine(48000, 1000, 0.5, 0.25)
    pcm = np.round(tone * 32767).astype(np.int16)
    write_pcm_wav(source, pcm, 48000)
    before = sha256(source)
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sha256(source) == before
    assert sample.byte_copied is False
    assert sample.dither_applied is False
    assert sample.sample_rate == TARGET_RATE
    assert sample.bit_depth == 16
    assert sample.channels == 1
    assert sample.frames == output_frame_count(tone.shape[0], 48000)
    assert sample.frames == 22050
    duration_error = abs(sample.frames / TARGET_RATE - tone.shape[0] / 48000)
    assert duration_error < 1 / TARGET_RATE
    decoded = read_audio(sample.pool_path)
    original_rms = float(np.sqrt(np.mean(tone**2)))
    copied_rms = float(np.sqrt(np.mean(decoded.samples**2)))
    level_db = 20 * np.log10(copied_rms / original_rms)
    assert abs(level_db) < 0.05
    assert sample.gain == 1.0


def test_short_48k_file_length_and_96k_stereo(tmp_path: Path) -> None:
    short = tmp_path / "blip.wav"
    pcm = np.round(sine(48000, 500, 1000 / 48000, 0.2) * 32767).astype(np.int16)
    assert pcm.shape[0] == 1000
    write_pcm_wav(short, pcm, 48000)
    short_result = import_samples([short], _pool(tmp_path))
    assert short_result.samples[0].frames == 919
    assert short_result.samples[0].frames == output_frame_count(1000, 48000)

    stereo = tmp_path / "loop.wav"
    tone = sine(96000, 1000, 0.1, 0.2, channels=2)
    write_pcm_wav(stereo, np.round(tone * 32767).astype(np.int16), 96000)
    wide = import_samples([stereo], tmp_path / "other" / "AUDIO")
    assert wide.samples[0].channels == 2
    assert wide.samples[0].sample_rate == TARGET_RATE
    assert wide.samples[0].frames == output_frame_count(tone.shape[0], 96000)
    decoded = read_audio(wide.samples[0].pool_path)
    # The quieter right channel is still the quieter channel.
    assert np.sqrt(np.mean(decoded.samples[:, 1] ** 2)) < np.sqrt(
        np.mean(decoded.samples[:, 0] ** 2)
    )


def test_quiet_file_is_not_normalised_and_hot_square_is_limited() -> None:
    quiet = sine(48000, 1000, 0.25, 0.1)[:, 0]
    hot = 0.99 * np.sign(np.sin(2 * np.pi * 1000 * np.arange(12000) / 48000))
    quiet_audio = _pcm(quiet, 48000, 24)
    hot_audio = _pcm(hot, 48000, 24)
    rng = np.random.default_rng(0)
    quiet_out = convert_audio(quiet_audio, bit_depth=None, rng=rng)
    hot_out = convert_audio(hot_audio, bit_depth=None, rng=rng)
    assert quiet_out.gain == 1.0
    assert quiet_out.dither_applied is False
    assert 0.7 < hot_out.gain < 0.9
    decoded = hot_out.pcm.astype(np.float64) / 8388608.0
    assert float(np.max(np.abs(decoded))) <= TRUE_PEAK_CEILING + (1 / 8388608)


def test_stuck_dc_is_removed_and_a_zero_ended_hit_is_not() -> None:
    stuck = np.full(4800, 0.2)
    hit = np.zeros(4800)
    hit[2000:2400] = np.hanning(400)
    stuck_out = convert_audio(_pcm(stuck, 48000, 24), bit_depth=None, rng=np.random.default_rng(0))
    hit_out = convert_audio(_pcm(hit, 48000, 24), bit_depth=None, rng=np.random.default_rng(0))
    assert stuck_out.dc_baseline_removed[0] == pytest.approx(0.2)
    assert float(np.max(np.abs(stuck_out.pcm))) == 0
    assert hit_out.dc_baseline_removed == (0.0,)
    assert float(np.max(np.abs(hit_out.pcm))) > 0
    impulse = convert_audio(
        _pcm(np.array([0.5]), 48000, 24), bit_depth=None, rng=np.random.default_rng(0)
    )
    assert impulse.dc_baseline_removed == (0.0,)
    assert float(np.max(np.abs(impulse.pcm))) > 0


def test_project_path_uses_forward_slashes_and_collisions_get_a_suffix(tmp_path: Path) -> None:
    first = tmp_path / "one" / "kick hat.wav"
    second = tmp_path / "two" / "kick hat.wav"
    first.parent.mkdir()
    second.parent.mkdir()
    write_pcm_wav(first, np.full((32, 1), 100, dtype=np.int16), 44100)
    write_pcm_wav(second, np.full((32, 1), 200, dtype=np.int16), 44100)
    result = import_samples([first, second], _pool(tmp_path))
    paths = [sample.project_path for sample in result.samples]
    assert paths == ["../AUDIO/kick hat.wav", "../AUDIO/kick hat-2.wav"]
    assert all("\\" not in path and path.startswith("../AUDIO/") for path in paths)
    assert first.read_bytes()[:4] == b"RIFF"
    assert second.read_bytes()[:4] == b"RIFF"


def test_casefold_collisions_and_audio_subfolders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upper = tmp_path / "a" / "Kick.wav"
    lower = tmp_path / "b" / "kick.wav"
    upper.parent.mkdir()
    lower.parent.mkdir()
    write_pcm_wav(upper, np.full((16, 1), 10, dtype=np.int16), 44100)
    write_pcm_wav(lower, np.full((16, 1), 20, dtype=np.int16), 44100)
    pool = _pool(tmp_path)
    result = import_samples([upper, lower], pool)
    assert result.samples[0].pool_path.name == "Kick.wav"
    assert result.samples[1].pool_path.name == "kick-2.wav"
    assert len({path.name.casefold() for path in pool.iterdir() if path.is_file()}) == 2
    assert result.samples[0].source_sha256 != result.samples[1].source_sha256

    again = tmp_path / "c" / "kick.wav"
    again.parent.mkdir()
    write_pcm_wav(again, np.full((16, 1), 30, dtype=np.int16), 44100)
    kicked = import_samples([again], pool / "kicks")
    assert kicked.samples[0].project_path == "../AUDIO/kicks/kick.wav"
    assert (pool / "kicks" / "kick.wav").read_bytes() == again.read_bytes()

    monkeypatch.chdir(pool)
    hat = tmp_path / "c" / "hat.wav"
    write_pcm_wav(hat, np.full((16, 1), 40, dtype=np.int16), 44100)
    dotted = import_samples([hat], Path("."))
    assert dotted.samples[0].project_path == "../AUDIO/hat.wav"

    rejected = tmp_path / "not-a-pool" / "kicks"
    with pytest.raises(ValueError, match="AUDIO"):
        import_samples([again], rejected)
    assert not rejected.exists()
    assert not rejected.parent.exists()


def test_pool_named_like_the_source_directory_does_not_clobber_it(tmp_path: Path) -> None:
    library = tmp_path / "AUDIO"
    library.mkdir()
    source = library / "kick.wav"
    write_pcm_wav(source, np.full((40, 1), 1234, dtype=np.int16), 44100)
    before = source.read_bytes()
    result = import_samples([source], library)
    assert source.read_bytes() == before
    assert result.samples[0].pool_path.name == "kick-2.wav"
    assert result.samples[0].pool_path.read_bytes() == before


def test_five_channels_are_rejected_and_the_source_stays(tmp_path: Path) -> None:
    source = tmp_path / "wide.wav"
    pcm = np.zeros((16, 5), dtype=np.int16)
    write_pcm_wav(source, pcm, 44100)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="mono or stereo"):
        import_samples([source], _pool(tmp_path))
    assert source.read_bytes() == before


def test_converted_container_defaults_to_wav_and_can_be_aiff(tmp_path: Path) -> None:
    source = tmp_path / "hat.wav"
    write_pcm_wav(source, np.round(sine(96000, 2000, 0.05, 0.2) * 32767).astype(np.int16), 96000)
    wav = import_samples([source], tmp_path / "a" / "AUDIO")
    aiff = import_samples([source], tmp_path / "b" / "AUDIO", container="aiff")
    assert wav.samples[0].pool_path.suffix == ".wav"
    assert aiff.samples[0].container == "aiff"
    assert aiff.samples[0].pool_path.suffix == ".aiff"
    assert read_audio(aiff.samples[0].pool_path).info.sample_rate == TARGET_RATE
    assert sha256(source) == wav.manifest[0].sha256


def test_float_wav_with_a_short_junk_chunk_still_imports(tmp_path: Path) -> None:
    source = tmp_path / "offset.wav"
    samples = np.linspace(-0.2, 0.2, 64, dtype=np.float32).reshape(-1, 1)
    blob = bytearray(write_float32_blob(samples, 48000))
    # A 2-byte JUNK chunk puts the float data on a 2-mod-4 boundary.
    junk = b"JUNK" + (2).to_bytes(4, "little") + b"\x00\x00"
    data_at = blob.find(b"data")
    blob[data_at:data_at] = junk
    # RIFF size includes the new chunk.
    size = int.from_bytes(blob[4:8], "little") + len(junk)
    blob[4:8] = size.to_bytes(4, "little")
    source.write_bytes(blob)
    before = sha256(source)
    result = import_samples([source], _pool(tmp_path))
    assert sha256(source) == before
    assert result.samples[0].sample_rate == TARGET_RATE
    assert result.samples[0].dither_applied is True
    assert result.samples[0].byte_copied is False


def write_float32_blob(samples: np.ndarray, sample_rate: int) -> bytes:
    from audio_factory import write_float32_wav
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "in.wav"
        write_float32_wav(path, samples, sample_rate)
        return path.read_bytes()


def test_8bit_wav_expands_to_16bit_without_dither(tmp_path: Path) -> None:
    import wave

    source = tmp_path / "old.wav"
    payload = bytes([128, 160, 96, 128])
    with wave.open(str(source), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(1)
        handle.setframerate(44100)
        handle.writeframes(payload)
    before = sha256(source)
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sha256(source) == before
    assert sample.byte_copied is False
    assert sample.dither_applied is False
    assert sample.bit_depth == 16
    assert sample.sample_rate == TARGET_RATE
    decoded = read_audio(sample.pool_path).samples[:, 0]
    # Unsigned 160 is +32/128. Expansion is a shift, so the code is exact.
    assert decoded[1] == pytest.approx(32 / 128)


def test_requesting_16bit_dithers_a_24bit_44100_file(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    pcm = np.full((64, 1), 256 * 100, dtype=np.int32)  # exact 16-bit codes, stored as 24
    write_pcm_wav(source, pcm, 44100)
    kept = import_samples([source], tmp_path / "keep" / "AUDIO")
    dropped = import_samples(
        [source], tmp_path / "drop" / "AUDIO", bit_depth=16, dither_seed=11
    )
    assert kept.samples[0].byte_copied is True
    assert dropped.samples[0].byte_copied is False
    assert dropped.samples[0].dither_applied is True
    assert dropped.samples[0].bit_depth == 16


def test_aifc_sowt_is_repacked_and_trailing_ssnd_bytes_are_not_audio(tmp_path: Path) -> None:
    import struct

    samples = np.array([1000, -1000, 0, 250], dtype=np.int16)
    source = tmp_path / "hat.aifc"
    source.write_bytes(_aifc_sowt(samples, 44100))
    before = sha256(source)
    result = import_samples([source], _pool(tmp_path))
    sample = result.samples[0]
    assert sha256(source) == before
    assert sample.byte_copied is False
    assert sample.dither_applied is False
    assert sample.container == "wav"
    decoded = np.rint(read_audio(sample.pool_path).samples[:, 0] * 32768.0)
    assert np.array_equal(decoded.astype(np.int16), samples)

    marked = bytearray(encode_aiff(samples.reshape(-1, 1).astype(np.int32), 44100, 16))
    mark = b"MARK" + struct.pack(">I", 4) + b"\x7f\x7f\x7f\x7f"
    marked += mark
    marked[4:8] = (int.from_bytes(marked[4:8], "big") + len(mark)).to_bytes(4, "big")
    # Claim two extra frames so a short SSND would have to borrow the MARK bytes.
    comm = marked.find(b"COMM")
    frames_at = comm + 8 + 2
    frames = int.from_bytes(marked[frames_at : frames_at + 4], "big")
    marked[frames_at : frames_at + 4] = (frames + 2).to_bytes(4, "big")
    short = tmp_path / "short.aiff"
    short.write_bytes(marked)
    with pytest.raises(UnsupportedAudio, match="SSND"):
        read_audio(short)


def test_nonfinite_float_and_fractional_aiff_rate_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "bad.wav"
    samples = np.zeros((8, 1), dtype=np.float32)
    samples[3, 0] = np.nan
    write_float32_wav(source, samples, 44100)
    before = sha256(source)
    with pytest.raises(UnsupportedAudio, match="NaN"):
        import_samples([source], _pool(tmp_path))
    assert sha256(source) == before

    aiff = bytearray(encode_aiff(np.array([[0], [1]], dtype=np.int32), 44100, 16))
    comm = aiff.find(b"COMM")
    aiff[comm + 16 : comm + 26] = _extended_80(44100.4)
    fractional = tmp_path / "frac.aiff"
    fractional.write_bytes(aiff)
    with pytest.raises(UnsupportedAudio, match="integer"):
        import_samples([fractional], tmp_path / "frac" / "AUDIO")

    with pytest.raises(UnsupportedAudio, match="finite"):
        _read_extended(bytes.fromhex("7fff") + (1 << 63).to_bytes(8, "big"))
    with pytest.raises(UnsupportedAudio, match="finite"):
        _read_extended((16383 + 80).to_bytes(2, "big") + (1 << 63).to_bytes(8, "big"))


def test_repeated_sources_keep_one_hash_and_two_copies(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    write_pcm_wav(source, np.full((8, 1), 5, dtype=np.int16), 44100)
    result = import_samples([source, source], _pool(tmp_path))
    assert result.samples[0].source_sha256 == result.samples[1].source_sha256
    assert result.samples[0].source_sha256 == result.manifest[0].sha256
    assert result.samples[0].pool_path.name == "kick.wav"
    assert result.samples[1].pool_path.name == "kick-2.wav"
    assert len(result.manifest) == 1


def _aifc_sowt(samples: np.ndarray, sample_rate: int) -> bytes:
    import struct

    payload = np.ascontiguousarray(samples, dtype="<i2").tobytes()
    comm = (
        struct.pack(">hIh", 1, samples.shape[0], 16)
        + _extended_80(float(sample_rate))
        + b"sowt"
        + b"\x04sowt"
    )
    ssnd = struct.pack(">II", 0, 0) + payload

    def chunk(ident: bytes, data: bytes) -> bytes:
        pad = b"\x00" if len(data) & 1 else b""
        return ident + struct.pack(">I", len(data)) + data + pad

    body = b"AIFC" + chunk(b"COMM", comm) + chunk(b"SSND", ssnd)
    return b"FORM" + struct.pack(">I", len(body)) + body


def _pcm(samples: np.ndarray, rate: int, bits: int) -> AudioData:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    info = AudioInfo("wav", "pcm", rate, int(values.shape[1]), bits, int(values.shape[0]))
    return AudioData(values, info)
