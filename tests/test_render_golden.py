"""Golden render fixtures: the reference renderer's output must not drift."""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.audition.render import RENDER_VERSION
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.rpc import RpcServer

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "render-golden"
CASES = sorted(GOLDEN.glob("*.json"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _decode(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        assert handle.getsampwidth() == 3
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.uint8)
        channels = handle.getnchannels()
        rate = handle.getframerate()
    triples = raw.reshape(-1, 3).astype(np.int32)
    value = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
    value = np.where(value >= 1 << 23, value - (1 << 24), value) / float(1 << 23)
    assert rate == 44100
    return value.reshape(-1, channels)


def test_fixture_set_is_present() -> None:
    assert len(CASES) >= 3
    for path in CASES:
        case = _load(path)
        assert case["schema"] == "ghostbreak.render-golden/1"
        assert case["name"] == path.stem
        assert case["expected"]["render_version"] == RENDER_VERSION


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_golden_render_matches(path: Path, tmp_path: Path) -> None:
    case = _load(path)
    request, expected = case["request"], case["expected"]
    document = PatternDocument.from_dict(request["pattern"])
    result = render_pattern(
        document,
        request["kit"],
        tempo=request["tempo"],
        scale=request["scale"],
        cache_dir=tmp_path,
    )

    assert result.sha256 == expected["sha256"], "reference render drifted"
    assert result.path.name == f"{expected['sha256']}.wav"
    assert hashlib.sha256(result.path.read_bytes()).hexdigest() == expected["sha256"]
    assert result.pattern_id == document.id
    for key in ("frames", "sample_rate", "channels", "bit_depth", "render_version"):
        assert getattr(result, key) == expected[key], key

    audio = _decode(result.path)
    assert audio.shape == (expected["frames"], expected["channels"])
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    assert rms == pytest.approx(expected["rms"], abs=expected["rms_tolerance"])
    assert peak == pytest.approx(expected["peak"], abs=expected["peak_tolerance"])
    assert result.rms == pytest.approx(rms, abs=1e-9)
    assert result.peak == pytest.approx(peak, abs=1e-9)


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_golden_render_over_rpc(path: Path, tmp_path: Path) -> None:
    case = _load(path)
    server = RpcServer(cache_dir=tmp_path)
    line = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "pattern.render", "params": case["request"]}
    )
    response = json.loads(server.handle_line(line))
    result = response["result"]
    expected = case["expected"]
    assert result["sha256"] == expected["sha256"]
    assert result["frames"] == expected["frames"]
    assert result["rms"] == pytest.approx(expected["rms"], abs=expected["rms_tolerance"])
    assert Path(result["path"]) == tmp_path.resolve() / f"{expected['sha256']}.wav"


def test_golden_pattern_ids_are_canonical() -> None:
    for path in CASES:
        pattern = _load(path)["request"]["pattern"]
        assert PatternDocument.from_dict(pattern).to_dict() == pattern
