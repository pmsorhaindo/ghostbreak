"""Pool names and paths: imports that must not replace or misname a copy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples.audio import encode_aiff, probe, read_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import display_key

from audio_factory import sine, write_float32_wav, write_pcm_wav
from test_import import _aifc_sowt


def _pool(tmp_path: Path) -> Path:
    return tmp_path / "set" / "AUDIO"


def _names(pool: Path) -> list[str]:
    return sorted(path.name for path in pool.iterdir())


def _hit(path: Path, value: int, rate: int = 44100) -> Path:
    """A ramp whose level is ``value``, so two hits never share their audio."""

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.linspace(value, 0, 400).astype(np.int16)[:, None]
    write_pcm_wav(path, pcm, rate)
    return path


def _float_hit(path: Path, frequency: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_float32_wav(path, sine(48000, frequency, 0.05, 0.5), 48000)
    return path


# --- a different source with a name the pool already holds ---------------------


def test_later_import_of_a_different_file_keeps_the_first_pool_copy(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pack_a = _hit(tmp_path / "a" / "kick.wav", 1000)
    pack_b = _hit(tmp_path / "b" / "kick.wav", 9000)
    first = import_samples([pack_a], pool).samples[0]
    second = import_samples([pack_b], pool).samples[0]
    assert first.pool_path.read_bytes() == pack_a.read_bytes()
    assert second.pool_path.read_bytes() == pack_b.read_bytes()
    assert first.project_path == "../AUDIO/kick.wav"
    assert second.project_path == "../AUDIO/kick-2.wav"


@pytest.mark.parametrize("bit_depth", [None, 16])
def test_later_import_of_a_different_converted_file_keeps_the_first_pool_copy(
    tmp_path: Path, bit_depth: int | None
) -> None:
    pool = _pool(tmp_path)
    pack_a = _float_hit(tmp_path / "a" / "kick.wav", 200.0)
    pack_b = _float_hit(tmp_path / "b" / "kick.wav", 900.0)
    first = import_samples([pack_a], pool, bit_depth=bit_depth).samples[0]
    before = first.pool_path.read_bytes()
    second = import_samples([pack_b], pool, bit_depth=bit_depth).samples[0]
    assert first.pool_path.read_bytes() == before
    assert second.pool_path.name == "kick-2.wav"


def test_import_keeps_a_pool_file_that_is_not_readable_audio(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pool.mkdir(parents=True)
    (pool / "kick.wav").write_bytes(b"not audio")
    sample = import_samples([_hit(tmp_path / "a" / "kick.wav", 1000)], pool).samples[0]
    assert (pool / "kick.wav").read_bytes() == b"not audio"
    assert sample.pool_path.name == "kick-2.wav"


def test_short_names_numbered_against_the_pool_keep_unique_display_keys(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    names = ("kick_one_AAAA.wav", "kick_two_BAAAA.wav")
    import_samples(
        [_hit(tmp_path / "a" / name, 1000 + i) for i, name in enumerate(names)],
        pool,
        short_names=True,
    )
    later = import_samples(
        [_hit(tmp_path / "b" / name, 9000 + i) for i, name in enumerate(names)],
        pool,
        short_names=True,
    ).samples
    assert len(_names(pool)) == 4
    assert len({display_key(sample.pool_path.stem) for sample in later}) == 2


# --- the documented re-import: same source, same pool name ---------------------


def test_reimporting_either_same_named_file_reuses_its_own_copy(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pack_a = _hit(tmp_path / "a" / "kick.wav", 1000)
    pack_b = _hit(tmp_path / "b" / "kick.wav", 9000)
    for source in (pack_a, pack_b):
        import_samples([source], pool)
    assert import_samples([pack_b], pool).samples[0].pool_path.name == "kick-2.wav"
    assert import_samples([pack_a], pool).samples[0].pool_path.name == "kick.wav"
    assert _names(pool) == ["kick-2.wav", "kick.wav"]


@pytest.mark.parametrize("bit_depth", [None, 16])
def test_reimporting_a_dithered_file_overwrites_its_copy(
    tmp_path: Path, bit_depth: int | None
) -> None:
    pool = _pool(tmp_path)
    source = _float_hit(tmp_path / "a" / "kick.wav", 200.0)
    first = import_samples([source], pool, bit_depth=bit_depth, dither_seed=1).samples[0]
    before = first.pool_path.read_bytes()
    second = import_samples([source], pool, bit_depth=bit_depth, dither_seed=2).samples[0]
    assert _names(pool) == ["kick.wav"]
    assert second.pool_path.read_bytes() != before


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({}, {"bit_depth": 16}),
        ({"bit_depth": 16}, {}),
        ({}, {"trim_tail": True}),
        ({"trim_tail": True, "fold_mono": True}, {}),
        ({"report_leading_silence": True, "trim_leading": True}, {"fold_mono": True}),
    ],
)
def test_reimporting_with_other_settings_overwrites_the_copy(
    tmp_path: Path, first: dict[str, object], second: dict[str, object]
) -> None:
    pool = _pool(tmp_path)
    source = tmp_path / "kick.wav"
    tone = sine(48000, 200.0, 0.3, 0.5) * np.exp(-np.arange(14400) / 1500.0).reshape(-1, 1)
    lead = np.zeros((960, 1))
    write_float32_wav(source, np.repeat(np.vstack([lead, tone]), 2, axis=1), 48000)
    import_samples([source], pool, **first)
    import_samples([source], pool, **second)
    assert _names(pool) == ["kick.wav"]


def test_reimporting_a_repacked_aifc_overwrites_its_copy(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    source = tmp_path / "kick.aifc"
    # A resting offset: the repack keeps it, a conversion would remove it.
    pcm = np.full((400, 1), 3000, dtype=np.int16)
    source.write_bytes(_aifc_sowt(pcm, 44100))
    first = import_samples([source], pool).samples[0]
    assert not first.byte_copied
    import_samples([source], pool)
    assert _names(pool) == ["kick.wav"]


# --- project paths -------------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "expected"),
    [
        ("set/AUDIO/audio", "../AUDIO/audio/kick.wav"),
        ("set/AUDIO/AUDIO", "../AUDIO/AUDIO/kick.wav"),
        ("set/AUDIO/kicks/audio", "../AUDIO/kicks/audio/kick.wav"),
        ("Audio/cards/set/AUDIO/kicks", "../AUDIO/kicks/kick.wav"),
        ("set/AUDIO/kicks/../snares", "../AUDIO/snares/kick.wav"),
    ],
)
def test_project_path_names_the_folder_the_copy_is_in(
    tmp_path: Path, folder: str, expected: str
) -> None:
    source = _hit(tmp_path / "src" / "kick.wav", 1000)
    sample = import_samples([source], tmp_path / folder).samples[0]
    assert sample.project_path == expected


def test_relative_pool_named_audio_inside_audio_keeps_both_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _hit(tmp_path / "src" / "kick.wav", 1000)
    _pool(tmp_path).mkdir(parents=True)
    monkeypatch.chdir(_pool(tmp_path))
    sample = import_samples([source], "audio").samples[0]
    assert sample.project_path == "../AUDIO/audio/kick.wav"


def test_pool_that_leaves_audio_through_dotdot_is_refused(tmp_path: Path) -> None:
    source = _hit(tmp_path / "src" / "kick.wav", 1000)
    with pytest.raises(ValueError, match="AUDIO"):
        import_samples([source], _pool(tmp_path) / ".." / "other")
    assert not (tmp_path / "set" / "other").exists()


# --- short names ---------------------------------------------------------------


def test_short_name_of_an_extensionless_aiff_copy_ends_in_aiff(tmp_path: Path) -> None:
    source = tmp_path / "kick"
    source.write_bytes(encode_aiff(np.arange(64, dtype=np.int16)[:, None], 44100, 16))
    sample = import_samples([source], _pool(tmp_path), short_names=True).samples[0]
    assert sample.byte_copied
    assert probe(sample.pool_path).container == "aiff"
    assert sample.pool_path.suffix == ".aiff"
    assert sample.project_path.endswith(".aiff")


def test_short_name_of_an_extensionless_wav_copy_ends_in_wav(tmp_path: Path) -> None:
    source = _hit(tmp_path / "kick.wav", 1000).rename(tmp_path / "kick")
    sample = import_samples([source], _pool(tmp_path), short_names=True).samples[0]
    assert sample.pool_path.suffix == ".wav"
    assert read_audio(sample.pool_path).info.container == "wav"
