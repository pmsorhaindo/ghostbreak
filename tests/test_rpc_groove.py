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


# Review fixes: anonymity, privacy, idempotency, edges, family order, dynamics


PRIVATE = "/Volumes/Secret Pack/kick.wav"


def test_no_profile_id_repeats_a_source(server, pool_file, loops, tmp_path, log) -> None:
    # A mixed folder gives -break and -toploop ids too: each is checked.
    _save(loops / "Mine-break.wav", render_hits(planted_break(), 172, 4, seed=5))
    alias = tmp_path / "Hidden Alias"
    alias.symlink_to(loops, target_is_directory=True)
    for params in (
        {"paths": [str(loops)], "id": "Mine"},
        {"paths": [str(alias)], "id": "Hidden Alias"},
        {"paths": [str(alias / "tops")], "id": "hidden-alias"},
        {"paths": [str(loops)], "id": "tops"},
        {"paths": [str(loops)], "id": "zz shaker 172bpm"},
        {"paths": [str(loops / "Mine-break.wav")], "id": "mine break"},
        {"paths": [str(loops)], "id": "DnB"},
        {"paths": [str(loops)], "id": "dnb-liquid"},
    ):
        response = _raw(server, "reference.analyze", **params)
        assert response["error"]["code"] == INVALID_PARAMS, params
        text = json.dumps(response)
        _clean(text, tmp_path=tmp_path)
        assert "Mine" not in text and "Alias" not in text
    assert not pool_file.exists()
    _clean(log.getvalue(), tmp_path=tmp_path)
    ids = [p["id"] for p in _call(server, "reference.analyze", paths=[str(loops)], id="Own")["profiles"]]
    assert ids == ["Own-break", "Own-toploop", "Own"]


def _family(server: RpcServer, genre: str = "jungle", **params: Any) -> dict[str, Any]:
    return _call(server, "patterns.generate_family", genre=genre, seed=2, name="RAIN", **params)


def test_apply_refuses_private_names_anywhere(server, app, loops, tmp_path, log) -> None:
    from ghostbreak.patterns.store import PatternStore

    _learn(server, loops)
    base = _family(server, save=False)["patterns"][0]
    loose = {key: value for key, value in base.items() if key != "id"}
    track = base["tracks"][0]
    for bad in (
        {**base, "meta": {"name": "Private.wav (DnB)"}},
        {**base, "meta": {"nested": {"source": PRIVATE}}},
        {**base, "meta": {"zz_secret.wav": 1}},
        {**base, "meta": {"list": [1, {"deep": ["Secret.aif"]}]}},
        {**loose, "style": "/Volumes/Secret Pack/snare.wav"},
        {**loose, "secret-snare.wav": 1},
        {**loose, "schema": PRIVATE},
        {**loose, "tracks": [{**track, "name": "SecretRecording.wav"}, *base["tracks"][1:]]},
        {**loose, "tracks": [{**track, PRIVATE: 1}, *base["tracks"][1:]]},
        {**loose, "provenance": {**base["provenance"], "generator": PRIVATE}},
        {**loose, "groove": {"source": "generated", "seed": 1, "intensity": 0.5,
                             "pattern_index": 0, "template_id": PRIVATE}},
    ):
        for params in (
            {"groove": {"intensity": 0.8}, "save": True},
            {"groove": {"template": "jungle-chopped", "intensity": 0}, "save": True},
        ):
            response = _raw(server, "groove.apply", pattern=bad, **params)
            assert response["error"]["code"] == INVALID_PARAMS, bad
            _clean(json.dumps(response), tmp_path=tmp_path)
        response = _raw(server, "groove.match_kits", template="my feel", kit_ids=["k1"], pattern=bad)
        assert response["error"]["code"] == INVALID_PARAMS
        _clean(json.dumps(response), tmp_path=tmp_path)
    assert not (app / "patterns").exists()

    # A stored pattern that already holds a private name is refused too.
    document = PatternDocument.from_dict({**base, "meta": {"name": "Private.wav"}})
    PatternStore(app).save([document])
    before = _tree(app)
    response = _raw(server, "groove.apply", pattern_id=document.id, groove={"intensity": 1}, save=True)
    assert response["error"]["code"] == INVALID_PARAMS
    _clean(json.dumps(response), tmp_path=tmp_path)
    assert _tree(app) == before
    _clean(log.getvalue(), tmp_path=tmp_path)

    # A clean inline document is grooved, saved and returned without anything private.
    clean = {**base, "meta": {"name": "Mine", "notes": "late hats"}}
    result = _call(server, "groove.apply", pattern=clean, groove={"intensity": 0.8}, save=True)
    assert result["grooved"] and result["pattern"]["meta"]["name"] == "Mine (jungle)"
    stored = _call(server, "patterns.get", pattern_id=result["pattern"]["id"])
    assert stored["pattern"] == result["pattern"]
    _clean(json.dumps(result), json.dumps(stored), log.getvalue(), tmp_path=tmp_path)


def test_zero_intensity_never_rewrites_a_stored_pattern(server, app) -> None:
    made = _family(server, "dnb")
    original = made["patterns"][1]
    before = _tree(app)
    forged = {**original, "meta": {"name": "Hijacked", "other": 1}}
    for params in ({"pattern": forged}, {"pattern_id": original["id"]}):
        for groove in ({"intensity": 0}, {"template": "dnb-liquid", "intensity": 0, "seed": 3}):
            result = _call(server, "groove.apply", groove=groove, save=True, **params)
            assert (result["saved"], result["grooved"]) == (False, False)
            assert result["pattern"]["id"] == original["id"]
    assert _tree(app) == before
    got = _call(server, "patterns.get", pattern_id=original["id"])
    assert got["pattern"] == original and got["name"] == "RAIN_B"
    assert got["pattern"]["meta"]["family_id"] == made["family"]["family_id"]
    listed = _call(server, "patterns.list")
    assert [len(f["patterns"]) for f in listed["families"]] == [4] and listed["ungrouped"] == []

    # Nor does a saved copy replace a record the library already holds.
    groove = {"template": "dnb-liquid", "intensity": 0.6}
    first = _call(server, "groove.apply", pattern_id=original["id"], groove=groove, save=True)
    again = _call(server, "groove.apply", pattern=forged, groove=groove, save=True)
    assert again["pattern"] == first["pattern"] and first["pattern"]["meta"]["name"] == "RAIN_B (dnb-liquid)"


def _named_kit(app: Path, kit_id: str, *, name: str = "Kit", kick: bytes | None = None) -> None:
    """A kit whose kick has a private file name, optionally with broken bytes."""

    _kit(app, kit_id)
    folder = app / "kits" / kit_id
    secret = folder / "samples" / "SecretRecording.wav"
    (folder / "samples" / "kick.wav").rename(secret)
    if kick is not None:
        secret.write_bytes(kick)
    samples = {role: {"path": f"samples/{role}.wav"} for role in ("snare", "hat", "perc")}
    samples["kick"] = {"path": "samples/SecretRecording.wav"}
    (folder / "kit.json").write_text(json.dumps({"name": name, "samples": samples}))


def test_match_kits_never_names_a_sample(server, app, pool_file, loops, tmp_path, log, monkeypatch) -> None:
    _learn(server, loops)
    pattern = generate_pattern_bank(3, 1, ["DnB"])[0].to_dict()
    _named_kit(app, "private", name="Secret Pack/kick.wav")
    _named_kit(app, "plain", name="Studio kit")
    ranked = _call(server, "groove.match_kits", template="my feel", kit_ids=["private", "plain"],
                   pattern=pattern)["kits"]
    assert {row["kit_id"]: row["name"] for row in ranked} == {"private": "private", "plain": "Studio kit"}
    _clean(json.dumps(ranked), tmp_path=tmp_path)

    _named_kit(app, "empty", kick=b"")
    _named_kit(app, "garbled", kick=b"RIFF0000WAVEnot really audio")
    _named_kit(app, "missing")
    (app / "kits" / "missing" / "samples" / "SecretRecording.wav").unlink()
    for kit_id in ("empty", "garbled", "missing"):
        response = _raw(server, "groove.match_kits", template="my feel", kit_ids=["plain", kit_id],
                        pattern=pattern)
        assert response["error"]["code"] == STORE_ERROR, kit_id
        assert "SecretRecording" not in json.dumps(response)
        _clean(json.dumps(response), tmp_path=tmp_path)

    from ghostbreak.kits import stored
    from ghostbreak.samples import audio

    for module, name, value in ((stored, "MAX_SAMPLE_SECONDS", 0.001), (audio, "MAX_SOURCE_BYTES", 64)):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            response = _raw(server, "groove.match_kits", template="my feel", kit_ids=["plain"],
                            pattern=pattern)
        assert response["error"]["code"] == STORE_ERROR, name
        assert response["error"]["data"]["detail"] == "kit_ids[0]: a sample could not be read or decoded"
    assert _code(server, "groove.match_kits", template="my feel", kit_ids=["../x"],
                 pattern=pattern) == INVALID_PARAMS
    _clean(log.getvalue(), tmp_path=tmp_path)


def test_bank_refuses_outward_edges_from_a_stored_pattern(server, app, card) -> None:
    from ghostbreak.generator.patterns import Break
    from ghostbreak.patterns.store import PatternStore
    from ghostbreak.project.breakbeat import Hit

    _kit(app, "k1")
    hits = (Hit(0, 1, 110), Hit(1, 5, 100), Hit(2, 3, 80), Hit(2, 64, 80))
    plain = Break("DnB", 170, hits)
    early = PatternDocument.from_break(plain, {(0, 1): -12})
    late = PatternDocument.from_break(plain, {(2, 64): 12})
    inward = PatternDocument.from_break(plain, {(0, 1): 5, (2, 64): -5})
    PatternStore(app).save([early, late, inward])
    for document in (early, late):
        plan = _call(server, "banks.preview_plan", slots=[{"pattern_id": document.id}], kit_id="k1",
                     micro_timing=True)
        assert plan["ready"] is False
        assert [(i["code"], i["slots"]) for i in plan["issues"] if i["level"] == "error"] == [
            ("micro-timing-edges", ["A01"])
        ]
        assert _code(server, "banks.build", slots=[{"pattern_id": document.id}], kit_id="k1",
                     micro_timing=True, set_name="EDGE", project_name="P") == INVALID_PARAMS
        assert not (card / "EDGE").exists()
        # On the grid nothing outward is written, so the plan is fine.
        assert _call(server, "banks.preview_plan", slots=[{"pattern_id": document.id}], kit_id="k1")["ready"]
    plan = _call(server, "banks.preview_plan", slots=[{"pattern_id": inward.id}], kit_id="k1",
                 micro_timing=True)
    assert plan["ready"] is True


def test_a_family_on_two_kits_stays_in_passes_whatever_the_grooves(server, app) -> None:
    for kit_id in ("k1", "k2"):
        _kit(app, kit_id)
    made = _family(server, "dnb")
    family_id, ids = made["family"]["family_id"], [p["id"] for p in made["patterns"]]
    want = [(i, "k1") for i in ids] + [(i, "k2") for i in ids]
    liquid = {"template": "dnb-liquid", "intensity": 0.8}
    for second in (
        {"template": "dnb-two-step", "intensity": 0.8},
        {**liquid, "intensity": 0.3},
        {**liquid, "seed": 77},
    ):
        slots = [
            {"family_id": family_id, "kit_id": "k1", "groove": liquid},
            {"family_id": family_id, "kit_id": "k2", "groove": second},
        ]
        plan = _call(server, "banks.preview_plan", slots=slots)
        assert [(s["pattern_id"], s["kit_id"]) for s in plan["slots"]] == want, second


def test_a_learned_feel_never_shapes_velocities_twice(server, pool_file, loops) -> None:
    from ghostbreak.groove import write_pool
    from ghostbreak.groove.templates import profile_from_dict

    profile = _learn(server, loops)
    # An older pool may hold a learned feel under a style's id. It is never used.
    styled = profile_from_dict({**profile, "template": {**profile["template"], "id": "DnB"}})
    write_pool(pool_file, [*read_pool(pool_file).values(), styled])
    rows = [row for row in _call(server, "groove.list")["templates"] if row["id"] == "DnB"]
    assert [(row["source"], row["has_feel"]) for row in rows] == [("style", False)]
    assert _call(server, "groove.get", template="DnB")["source"] == "style"
    assert _code(server, "groove.save", profile={**profile, "template": {**profile["template"], "id": "DnB"}},
                 replace=True) == INVALID_PARAMS

    plain = generate_pattern_bank(5, 1, ["DnB"])[0].to_dict()
    velocities = [s["velocity"] for t in plain["tracks"] for s in t["steps"]]
    once = _call(server, "groove.apply", pattern=plain, groove={"template": "DnB", "intensity": 0.05})
    twice = _call(server, "groove.apply", pattern=once["pattern"], groove={"template": "DnB", "intensity": 0.05})
    for result in (once, twice):
        assert [s["velocity"] for t in result["pattern"]["tracks"] for s in t["steps"]] == velocities

    # A learned feel at low intensity can round its timing away, but not its record.
    shaped = _call(server, "groove.apply", pattern=plain, groove={"template": "my feel", "intensity": 0.05})
    assert shaped["pattern"]["groove"]["template_id"] == "my feel"
    for template in ("my feel", "DnB"):
        response = _raw(server, "groove.apply", pattern=shaped["pattern"],
                        groove={"template": template, "intensity": 0.05})
        assert "already has a groove" in response["error"]["data"]["detail"]


def test_an_existing_copy_holding_a_private_name_is_refused(server, app, tmp_path, log) -> None:
    from ghostbreak.patterns.store import PatternStore

    clean = {**_family(server, save=False)["patterns"][0], "meta": {"name": "Mine"}}
    groove = {"template": "jungle-chopped", "intensity": 0.8}
    copy = _call(server, "groove.apply", pattern=clean, groove=groove)["pattern"]
    # Metadata is not part of the id, so a stored copy can differ in it alone.
    tainted = PatternDocument.from_dict({**copy, "meta": {"nested": {"source": PRIVATE}}})
    assert tainted.id == copy["id"]
    PatternStore(app).save([tainted])
    before = _tree(app)
    response = _raw(server, "groove.apply", pattern=clean, groove=groove, save=True)
    assert response["error"]["code"] == INVALID_PARAMS
    assert _tree(app) == before
    assert PatternStore(app).load(copy["id"]).document == tainted
    _clean(json.dumps(response), log.getvalue(), tmp_path=tmp_path)


def test_a_bank_plan_never_shows_a_path_like_template_id(server, app, card, tmp_path, log) -> None:
    from dataclasses import replace

    from ghostbreak.patterns.store import PatternStore

    _kit(app, "k1")
    grooved = generate_pattern_bank(3, 1, ["DnB"], groove_intensity=0.5)[0]
    # An older version could record any nonempty id, a sample path included.
    legacy = PatternDocument.from_dict(
        replace(grooved, groove=replace(grooved.groove, template_id="/Volumes/Secret Pack/Loop.wav")).to_dict()
    )
    PatternStore(app).save([legacy])
    slots = [{"pattern_id": legacy.id}]
    plan = _call(server, "banks.preview_plan", slots=slots, kit_id="k1", micro_timing=True)
    built = _call(server, "banks.build", slots=slots, kit_id="k1", micro_timing=True,
                  set_name="LEGACY", project_name="P")
    for result in (plan, built["plan"]):
        assert result["slots"][0]["groove"] == {"template": None, "intensity": 0.5, "seed": 3}
    # The kit's own sample names are listed by design; the template path never is.
    for text in (json.dumps(plan), json.dumps(built), log.getvalue()):
        assert not any(secret in text for secret in ("Secret", "Volumes", "Loop.wav"))


def _legacy_learned_dnb() -> PatternDocument:
    """A document as an older version wrote it: a learned feel recorded as ``DnB``.

    At this intensity the feel's timing rounds to nothing, so only the shifted
    velocities show it was ever applied.
    """

    from dataclasses import replace

    from ghostbreak.generator import apply_groove, generate_bank, get_template, groove_offsets
    from ghostbreak.model.pattern_doc import Groove, Provenance

    plain = generate_bank(5, 1, ["DnB"])[0]
    feel = replace(SUBGENRES["dnb-liquid"].template, id="my feel")
    shaped, offsets = apply_groove(plain, seed=5, intensity=0.05, pattern_index=0, template=feel)
    assert offsets == {} and shaped.hits != plain.hits
    # The built-in DnB timing rounds away too, so timing alone cannot tell them apart.
    assert groove_offsets(shaped, seed=5, intensity=0.05, template=get_template("DnB")) == {}
    return PatternDocument.from_break(
        shaped, offsets,
        groove=Groove("generated", seed=5, intensity=0.05, pattern_index=0, template_id="DnB"),
        provenance=Provenance(generator="generate_bank", seed=5),
    )


def test_a_legacy_learned_feel_under_a_style_id_is_never_applied_again(server, app) -> None:
    from ghostbreak.patterns.store import PatternStore

    _kit(app, "k1")
    legacy = _legacy_learned_dnb()
    PatternStore(app).save([legacy])
    for groove in ({"template": "DnB", "intensity": 0.05}, {"template": "dnb-liquid", "intensity": 0.5}):
        for params in ({"pattern": legacy.to_dict()}, {"pattern_id": legacy.id}):
            response = _raw(server, "groove.apply", groove=groove, **params)
            assert "already has a groove" in response["error"]["data"]["detail"], (groove, params)
        response = _raw(server, "banks.preview_plan", slots=[{"pattern_id": legacy.id}], kit_id="k1",
                        groove=groove, micro_timing=True)
        assert "slots[0]: the pattern already has a groove" in response["error"]["data"]["detail"]
        assert _code(server, "banks.build", slots=[{"pattern_id": legacy.id}], kit_id="k1", groove=groove,
                     micro_timing=True, set_name="TWICE", project_name="P") == INVALID_PARAMS

    # A genuine style default leaves the generated velocities, so it can still be replaced.
    styled = generate_pattern_bank(5, 1, ["DnB"], groove_intensity=0.05)[0]
    assert styled.groove.template_id == "DnB"
    _call(server, "groove.apply", pattern=styled.to_dict(), groove={"template": "dnb-liquid", "intensity": 0.5})


def test_a_bank_groove_every_slot_overrides_is_still_checked(server, app) -> None:
    _kit(app, "k1")
    pattern_id = _family(server, "dnb")["patterns"][0]["id"]
    slots = [{"pattern_id": pattern_id, "groove": None}]
    for groove in ({"intensity": 2}, {"intensity": False}, {"intensity": "0.5"},
                   {"intensity": 0.5, "seed": "3"}, {"intensity": 0.5, "seed": True}):
        assert _code(server, "banks.preview_plan", slots=slots, kit_id="k1", groove=groove) == INVALID_PARAMS, groove
    assert _call(server, "banks.preview_plan", slots=slots, kit_id="k1", groove={"intensity": 0.5, "seed": 3})


MULTI_STYLE = {"seed": 5, "count": 4, "styles": ["DnB", "house"], "groove": {"intensity": 0.5}}


def test_patterns_from_a_custom_style_sequence_can_be_grooved_again(server, app, card) -> None:
    from ghostbreak.patterns.store import PatternStore

    _kit(app, "k1")
    liquid = {"template": "dnb-liquid", "intensity": 0.5}
    bank = _call(server, "generate.bank", **MULTI_STYLE)["patterns"]
    candidates = _call(server, "generate.candidates", rank=False, **MULTI_STYLE)["candidates"]
    assert [c["pattern"] for c in sorted(candidates, key=lambda c: c["index"])] == bank
    assert [doc["style"] for doc in bank] == ["DnB", "house", "DnB", "house"]
    for index, pattern in enumerate(bank):
        assert pattern["meta"]["bank_generation"] == {"styles": ["DnB", "house"], "count": 4, "index": index}
        got = _call(server, "groove.apply", pattern=pattern, groove=liquid)
        assert got["grooved"] and got["pattern"]["groove"]["template_id"] == "dnb-liquid"
    documents = [PatternDocument.from_dict(doc) for doc in bank]
    PatternStore(app).save(documents)
    slots = [{"pattern_id": doc.id} for doc in documents]
    plan = _call(server, "banks.preview_plan", slots=slots, kit_id="k1", groove=liquid, micro_timing=True)
    assert plan["ready"] and [s["slot"] for s in plan["slots"]] == ["A01", "A02", "A03", "A04"]
    assert all(s["groove"]["template"] == "dnb-liquid" for s in plan["slots"])
    built = _call(server, "banks.build", slots=slots, kit_id="k1", groove=liquid, micro_timing=True,
                  set_name="MULTI", project_name="P")
    assert built["built"] and built["plan"] == plan
    assert (card / "MULTI").is_dir()


def test_every_two_style_sequence_can_be_grooved_again() -> None:
    from itertools import permutations

    liquid = find_template("dnb-liquid")
    for order in permutations(STYLES, 2):
        for document in generate_pattern_bank(5, 4, list(order), groove_intensity=0.5):
            groove_document(document, liquid, intensity=0.5)


def test_a_bank_record_is_checked_never_trusted() -> None:
    from dataclasses import replace

    liquid = find_template("dnb-liquid")
    document = generate_pattern_bank(5, 4, ["DnB", "house"], groove_intensity=0.5)[3]
    record = dict(document.meta["bank_generation"])
    for forged in ({**record, "index": 2}, {**record, "styles": ["house"]}, {**record, "count": 3},
                   {**record, "index": 4}, {**record, "index": True}, {**record, "styles": "DnB"},
                   "nonsense"):
        with pytest.raises(ValueError, match="already has a groove"):
            groove_document(replace(document, meta={"bank_generation": forged}), liquid, intensity=0.5)
    # Without the record only the default sequences are tried, as before.
    with pytest.raises(ValueError, match="already has a groove"):
        groove_document(replace(document, meta={}), liquid, intensity=0.5)
    # A record naming the legacy pattern's own place cannot hide the dynamics it holds.
    legacy = _legacy_learned_dnb()
    claimed = replace(legacy, meta={"bank_generation": {"styles": ["DnB"], "count": 1, "index": 0}})
    with pytest.raises(ValueError, match="already has a groove"):
        groove_document(claimed, liquid, intensity=0.5)


def test_a_plan_shows_only_text_display_metadata(server, app) -> None:
    from dataclasses import replace

    from ghostbreak.patterns.store import PatternStore

    _kit(app, "k1")
    plain = generate_pattern_bank(5, 1, ["DnB"])[0]
    odd = replace(plain, meta={"name": {"first": "A"}, "family_id": 3, "variation_label": ["B"]})
    PatternStore(app).save([odd])
    slot, = _call(server, "banks.preview_plan", slots=[{"pattern_id": odd.id}], kit_id="k1")["slots"]
    assert (slot["name"], slot["family_id"], slot["variation_label"]) == (None, None, None)
