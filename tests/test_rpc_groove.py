"""``reference.analyze``, ``groove.*`` and the ``groove`` param of the other methods (#108)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from groove_factory import SR, planted_break, planted_toploop, render_hits
from ghostbreak.generator import STYLES
from ghostbreak.generator.variations import generate_family
from ghostbreak.groove import SUBGENRES, find_template, read_pool
from ghostbreak.model.generate import generate_pattern_bank, groove_document
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.microtiming import get_micro_offset
from ghostbreak.rpc import RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import (
    INVALID_PARAMS, KIT_NOT_FOUND, PATTERN_NOT_FOUND, STORE_ERROR,
)
from test_custom_bank_library import _call, _code, _kit, _raw, _tree

SECRETS = ("Secret", "zz_", ".wav", "Vol 9", "sealed")


@pytest.fixture
def pool_file(tmp_path: Path, monkeypatch) -> Path:
    """The learned-template file of a fake checkout. It does not exist yet."""

    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.chdir(checkout)
    return checkout / "data" / "private" / "groove" / "templates.json"


@pytest.fixture
def app(tmp_path: Path) -> Path:
    folder = tmp_path / "app"
    folder.mkdir()
    return folder


@pytest.fixture
def card(tmp_path: Path) -> Path:
    folder = tmp_path / "volume" / "card"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def server(tmp_path: Path, pool_file: Path, app: Path, card: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache", app_data=app, test_card=card)


@pytest.fixture
def log() -> io.StringIO:
    stream = io.StringIO()
    rpc_server.configure_logging(stream)
    return stream


def _save(path: Path, audio: np.ndarray) -> None:
    write_pcm_wav(path, np.rint(audio / np.abs(audio).max() * 30_000).astype(np.int16), SR)


@pytest.fixture
def loops(tmp_path: Path) -> Path:
    folder = tmp_path / "Secret Pack Vol 9"
    (folder / "tops").mkdir(parents=True)
    for seed in range(2):
        _save(folder / f"zz_break_{seed}_172bpm.wav", render_hits(planted_break(), 172, 4, seed=seed))
    _save(folder / "tops" / "zz_shaker_172bpm.wav", render_hits(planted_toploop(), 172, 4))
    (folder / "zz_broken.wav").write_bytes(b"not audio")
    return folder


def _clean(*texts: str, tmp_path: Path) -> None:
    for text in texts:
        for secret in (*SECRETS, str(tmp_path)):
            assert secret not in text


# reference.analyze


def test_analysis_is_anonymous_and_writes_nothing(
    server, pool_file, loops, tmp_path, log
) -> None:
    before = _tree(tmp_path)
    response = _raw(server, "reference.analyze", paths=[str(loops)], id="my feel", style="DnB")
    result = response["result"]
    assert _tree(tmp_path) == before
    _clean(json.dumps(response), log.getvalue(), tmp_path=tmp_path)
    assert "reference.analyze" in log.getvalue()

    assert [(p["id"], p["kind"], p["loops"]) for p in result["profiles"]] == [
        ("my feel-break", "break", 2), ("my feel-toploop", "toploop", 1), ("my feel", "hybrid", 1),
    ]
    assert all(p["has_feel"] and p["has_texture"] and not p["shareable"] for p in result["profiles"])
    assert result["profiles"][0]["profile"]["template"]["swing"] == 4
    assert [loop["kind"] for loop in result["loops"]] == ["break", "break", "toploop"]
    assert result["loops"][0]["bpm"] == 172 and result["loops"][0]["swing_ticks"] == pytest.approx(4, abs=0.5)
    assert result["skipped"] == {"unreadable": 1}


def test_single_files_count_once(server, loops) -> None:
    path = str(loops / "tops" / "zz_shaker_172bpm.wav")
    result = _call(server, "reference.analyze", paths=[path, path, str(loops / "tops")])
    assert [(p["id"], p["loops"]) for p in result["profiles"]] == [("reference", 1)]
    assert result["skipped"] == {"same file again": 2}


def test_nothing_measurable_is_an_empty_result(server, loops) -> None:
    result = _call(server, "reference.analyze", paths=[str(loops / "zz_broken.wav")])
    assert result == {"profiles": [], "loops": [], "skipped": {"unreadable": 1}}


def test_bad_analysis_requests_never_repeat_a_path(server, loops, tmp_path, log) -> None:
    note = loops / "sealed.txt"
    note.write_text("x")
    good = {"paths": [str(loops)]}
    for params in (
        {},
        {"paths": []},
        {"paths": str(loops)},
        {"paths": [str(loops)] * 65},
        {"paths": [str(loops / "zz_gone.wav")]},
        {"paths": [str(note)]},
        {"paths": ["Secret Pack Vol 9"]},
        {"paths": [str(loops) + "\0"]},
        {**good, "limit": 2},
        {**good, "id": str(loops)},
        {**good, "id": "secret-pack vol9"},
        {**good, "id": "ZZ break 0 172bpm"},
        {**good, "id": "x" * 60},
        {**good, "style": str(loops)},
        {**good, "kind": str(loops)},
        {**good, "bpm": 20},
        {**good, "min_fit": 2},
        {**good, str(loops / "zz_break.wav"): 1},
    ):
        response = _raw(server, "reference.analyze", **params)
        assert response["error"]["code"] == INVALID_PARAMS, params
        _clean(json.dumps(response), tmp_path=tmp_path)
    _clean(log.getvalue(), tmp_path=tmp_path)


def test_an_unreadable_folder_is_a_quiet_store_error(server, loops, tmp_path, monkeypatch) -> None:
    def refuse(path: Path):
        raise PermissionError(13, "denied", str(path))

    monkeypatch.setattr(Path, "iterdir", refuse)
    response = _raw(server, "reference.analyze", paths=[str(loops)])
    assert response["error"]["code"] == STORE_ERROR
    _clean(json.dumps(response), tmp_path=tmp_path)


# groove.list, get, save, delete


def _learn(server: RpcServer, loops: Path, template_id: str = "my feel") -> dict[str, Any]:
    result = _call(server, "reference.analyze", paths=[str(loops)], id=template_id, style="DnB")
    profile = result["profiles"][-1]["profile"]
    assert _call(server, "groove.save", profile=profile)["saved"]
    return profile


def test_learned_templates_are_saved_listed_and_deleted(
    server, pool_file, loops, tmp_path, log
) -> None:
    listed = _call(server, "groove.list")
    assert listed["learned_readable"] is True
    assert [row["id"] for row in listed["templates"]] == [*STYLES, *SUBGENRES]
    assert {row["source"] for row in listed["templates"]} == {"style", "subgenre"}

    profile = _learn(server, loops)
    _clean(pool_file.read_text(), log.getvalue(), tmp_path=tmp_path)
    assert list(read_pool(pool_file)) == ["my feel"]
    got = _call(server, "groove.get", template="my feel")
    assert (got["profile"], got["source"]) == (profile, "learned")
    rows = _call(server, "groove.list", style="DnB")["templates"]
    assert [row["id"] for row in rows] == [
        "DnB", "dnb-two-step", "dnb-liquid", "dnb-halftime", "my feel",
    ]
    assert _call(server, "groove.get", template="house-deep")["origin"] == "design"

    assert _code(server, "groove.save", profile=profile) == INVALID_PARAMS
    assert _call(server, "groove.save", profile=profile, replace=True)["replaced"] is True
    assert _call(server, "groove.delete", template="my feel")["deleted"] is True
    assert _code(server, "groove.get", template="my feel") == INVALID_PARAMS
    assert _code(server, "groove.delete", template="my feel") == INVALID_PARAMS
    assert _code(server, "groove.delete", template="jungle") == INVALID_PARAMS


def test_save_has_no_room_for_a_source(server, pool_file, loops, tmp_path) -> None:
    profile = _call(server, "reference.analyze", paths=[str(loops)])["profiles"][0]["profile"]
    secret = str(loops / "zz_break_0_172bpm.wav")
    template = profile["template"]
    for bad in (
        secret, None, {}, {**profile, "source": secret}, {**profile, secret: 1},
        {**profile, "basis": [secret]}, {**profile, "style": secret}, {**profile, "kind": secret},
        {**profile, "loops": secret}, {**profile, "origin": "design"},
        {**profile, "template": {**template, "id": secret}},
        {**profile, "template": {**template, "id": "jungle"}},
        {**profile, "template": {**template, "id": "house-deep"}},
        {**profile, "template": {**template, "path": secret}},
        {**profile, "template": {**template, "swing": secret}},
        {**profile, "histograms": {secret: []}},
    ):
        response = _raw(server, "groove.save", profile=bad)
        assert response["error"]["code"] == INVALID_PARAMS, bad
        _clean(json.dumps(response), tmp_path=tmp_path)
    assert not pool_file.exists()


def test_a_damaged_or_linked_pool(server, pool_file, tmp_path, loops) -> None:
    profile = _learn(server, loops)
    pool_file.write_text('{"zz_secret": 1}')
    listed = _call(server, "groove.list")
    assert listed["learned_readable"] is False and len(listed["templates"]) == 17
    for method, params in (
        ("groove.get", {"template": "jungle"}),
        ("groove.save", {"profile": profile}),
        ("groove.delete", {"template": "my feel"}),
        ("generate.bank", {"groove": {"template": "jungle", "intensity": 1}}),
    ):
        response = _raw(server, method, **params)
        assert response["error"]["code"] == STORE_ERROR
        _clean(json.dumps(response), tmp_path=tmp_path)
    assert _call(server, "generate.bank", count=1)["count"] == 1  # No template, no pool.
    assert pool_file.read_text() == '{"zz_secret": 1}'

    outside = tmp_path / "outside"
    pool_file.parent.rename(outside)
    pool_file.parent.symlink_to(outside, target_is_directory=True)
    assert _code(server, "groove.save", profile=profile) == STORE_ERROR
    assert list(outside.iterdir()) == [outside / "templates.json"]


# The groove param


def test_generation_methods_take_a_template(server, loops) -> None:
    _learn(server, loops)
    template = read_pool(Path("data/private/groove/templates.json"))["my feel"].template
    groove = {"template": "my feel", "intensity": 0.7, "seed": 4}
    want = [d.to_dict() for d in generate_pattern_bank(
        9, 3, ["DnB"], groove_seed=4, groove_intensity=0.7, groove_template=template
    )]
    params = {"seed": 9, "count": 3, "styles": ["DnB"]}
    assert _call(server, "generate.bank", **params, groove=groove)["patterns"] == want
    found = _call(server, "generate.candidates", **params, groove=groove, rank=False)
    assert [c["pattern"] for c in found["candidates"]] == want
    found = _call(server, "generate.candidates", **params, groove={"template": "my feel"}, rank=False)
    assert {c["pattern"]["groove"]["intensity"] for c in found["candidates"]} == {0.5}

    made = _call(server, "patterns.generate_family", genre="dnb", seed=9, groove_intensity=0.7,
                 groove_template="my feel")
    family = generate_family("dnb", seed=9, groove_intensity=0.7, groove_template=template)
    assert made["patterns"] == [d.to_dict() for d in family.patterns]


def test_intensity_zero_is_the_plain_output(server) -> None:
    zero = {"template": "dnb-liquid", "intensity": 0}
    assert _call(server, "generate.bank", groove=zero) == _call(server, "generate.bank")
    assert _call(server, "patterns.generate_family", genre="dnb", groove_intensity=0,
                 groove_template="dnb-liquid") == _call(
        server, "patterns.generate_family", genre="dnb")


def test_groove_param_errors(server) -> None:
    for method, params in (
        ("generate.bank", {"groove": {"template": "dnb-liquid"}}),
        ("generate.bank", {"groove": {"template": "nope", "intensity": 0}}),
        ("generate.bank", {"groove": {"template": 3, "intensity": 1}}),
        ("generate.bank", {"groove": {"template": "jungle", "intensity": 2}}),
        ("generate.bank", {"groove": {"name": "jungle"}}),
        ("generate.candidates", {"groove": {"template": "nope"}}),
        ("patterns.generate_family", {"genre": "dnb", "groove_template": "dnb-liquid"}),
        ("patterns.generate_family", {"genre": "dnb", "groove_template": "no", "groove_intensity": 1}),
    ):
        assert _code(server, method, **params) == INVALID_PARAMS, params


def test_apply_returns_a_grooved_copy(server, app) -> None:
    made = _call(server, "patterns.generate_family", genre="jungle", seed=2, name="RAIN")
    source = PatternDocument.from_dict(made["patterns"][1])
    groove = {"template": "jungle-chopped", "intensity": 0.8}
    stored = len(_tree(app))
    result = _call(server, "groove.apply", pattern_id=source.id, groove=groove)
    want = groove_document(source, find_template("jungle-chopped"), intensity=0.8)
    assert result["saved"] is False and result["pattern"]["id"] == want.id
    assert len(_tree(app)) == stored
    assert _call(server, "groove.apply", pattern=source.to_dict(), groove=groove) == result

    saved = _call(server, "groove.apply", pattern_id=source.id, groove=groove, save=True)
    listed = _call(server, "patterns.list", genre="jungle")
    # The copy stands alone, so the family still holds its own four members.
    assert [len(f["patterns"]) for f in listed["families"]] == [4]
    assert [(p["pattern_id"], p["name"]) for p in listed["ungrouped"]] == [
        (saved["pattern"]["id"], "RAIN_B (jungle-chopped)")
    ]
    for params, code in (
        ({"pattern_id": source.id}, INVALID_PARAMS),
        ({"pattern_id": source.id, "groove": {}}, INVALID_PARAMS),
        ({"groove": groove}, INVALID_PARAMS),
        ({"pattern_id": source.id, "pattern": source.to_dict(), "groove": groove}, INVALID_PARAMS),
        ({"pattern_id": saved["pattern"]["id"], "groove": groove}, INVALID_PARAMS),
        ({"pattern_id": "0" * 64, "groove": groove}, PATTERN_NOT_FOUND),
    ):
        assert _code(server, "groove.apply", **params) == code


# banks.*


def _bank(built: dict[str, Any]) -> bytearray:
    return bytearray(Path(built["project_dir"], "bank01.work").read_bytes())


def test_bank_groove_equals_a_family_generated_with_it(server, app) -> None:
    _kit(app, "k1")
    options = {"genre": "dnb", "subgenre": "liquid", "seed": 9}
    plain = _call(server, "patterns.generate_family", **options)
    groove = {"template": "dnb-liquid", "intensity": 0.9}
    made = _call(server, "patterns.generate_family", **options, groove_intensity=0.9,
                 groove_template="dnb-liquid")

    def build(name: str, family: dict[str, Any], **params: Any) -> dict[str, Any]:
        return _call(server, "banks.build", slots=[{"family_id": family["family"]["family_id"]}],
                     kit_id="k1", set_name=name, project_name="P", **params)

    grid = build("GRID", plain, micro_timing=True)
    exported = build("EXPORTED", plain, micro_timing=True, groove=groove)
    generated = build("GENERATED", made, micro_timing=True)
    assert _bank(exported) == _bank(generated) != _bank(grid)
    zero = build("ZERO", plain, micro_timing=True, groove={**groove, "intensity": 0})
    assert _bank(zero) == _bank(grid)
    assert exported["preflight"]["listing"] == exported["preflight"]["project"] == "passed"

    # Slots still name the stored patterns, which stay on the grid.
    slots = exported["plan"]["slots"]
    assert [s["pattern_id"] for s in slots] == [p["id"] for p in plain["patterns"]]
    assert {json.dumps(s["groove"], sort_keys=True) for s in slots} == {
        '{"intensity": 0.9, "seed": 9, "template": "dnb-liquid"}'
    }
    assert {s["groove"] for s in grid["plan"]["slots"]} == {None}

    data = _bank(exported)
    ticks = [get_micro_offset(data, i, t, s) for i in range(4) for t in range(4) for s in range(1, 65)]
    assert any(ticks) and all(-23 <= tick <= 23 for tick in ticks)
    for index in range(4):
        for track in range(4):
            assert get_micro_offset(data, index, track, 1) >= 0
            assert get_micro_offset(data, index, track, 64) <= 0

    # Without micro-timing the dynamics remain and the plan says what was dropped.
    levels = build("LEVELS", plain, groove=groove)
    assert _bank(levels) not in (_bank(grid), _bank(exported))
    assert "micro-timing-not-written" in {i["code"] for i in levels["plan"]["issues"]}


def test_slots_can_override_or_refuse_the_bank_groove(server, app) -> None:
    _kit(app, "k1")
    ids = [p["id"] for p in _call(server, "patterns.generate_family", genre="house")["patterns"]]
    shaped = _call(server, "groove.apply", pattern_id=ids[0], save=True,
                   groove={"template": "house-deep", "intensity": 1})["pattern"]["id"]
    bank = {"template": "house-garage", "intensity": 1, "seed": 3}
    slots = [
        {"pattern_id": ids[0]},
        {"pattern_id": ids[1], "groove": {"intensity": 0.5}},
        {"pattern_id": shaped, "groove": None},
        {"pattern_id": ids[2], "groove": None},
    ]
    plan = _call(server, "banks.preview_plan", slots=slots, kit_id="k1", groove=bank)
    found = {slot["pattern_id"]: slot["groove"] for slot in plan["slots"]}
    assert found[ids[0]] == bank and found[ids[1]]["template"] == "house"
    assert found[shaped]["template"] == "house-deep" and found[ids[2]] is None

    response = _raw(server, "banks.preview_plan", slots=[{"pattern_id": shaped}], kit_id="k1", groove=bank)
    assert response["error"]["code"] == INVALID_PARAMS
    assert "slots[0]: the pattern already has a groove" in response["error"]["data"]["detail"]
    for groove in ({"template": "house-deep"}, {"template": "no", "intensity": 1}, {"intensity": 2}, 3):
        assert _code(server, "banks.preview_plan", slots=slots[:1], kit_id="k1", groove=groove) == INVALID_PARAMS


# groove.match_kits


def test_kits_are_ranked_by_the_learned_texture(server, app, pool_file, card) -> None:
    for kit_id, base in (("k1", 100), ("k2", 1500)):
        _kit(app, kit_id, base=base)
    document = generate_pattern_bank(3, 1, ["DnB"])[0]

    # Learn the texture of the pattern played on k2 itself.
    render = _call(server, "pattern.render", pattern=document.to_dict(), kit_id="k2")
    result = _call(server, "reference.analyze", paths=[render["path"]], id="bright", min_fit=0)
    _call(server, "groove.save", profile=result["profiles"][0]["profile"])
    before = _tree(app)
    ranked = _call(server, "groove.match_kits", template="bright", kit_ids=["k1", "k2"],
                   pattern=document.to_dict())["kits"]
    assert [row["kit_id"] for row in ranked] == ["k2", "k1"]
    assert ranked[0]["distance"] < 0.2 < ranked[1]["distance"]
    assert _tree(app) == before

    pattern = document.to_dict()
    for params, code in (
        ({"template": "jungle-chopped", "kit_ids": ["k1"], "pattern": pattern}, INVALID_PARAMS),
        ({"template": "bright", "kit_ids": [], "pattern": pattern}, INVALID_PARAMS),
        ({"template": "bright", "kit_ids": ["k1"]}, INVALID_PARAMS),
        ({"template": "bright", "kit_ids": ["gone"], "pattern": pattern}, KIT_NOT_FOUND),
    ):
        assert _code(server, "groove.match_kits", **params) == code
