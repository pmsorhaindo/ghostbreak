"""Pattern store, combo ratings, custom bank builder and their RPC methods (#150)."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio_factory import sine, write_pcm_wav
from ghostbreak.generator.variations import generate_family
from ghostbreak.kits.stored import load_stored_kit
from ghostbreak.model.pattern_doc import PatternDocument, Step
from ghostbreak.patterns.combo_ratings import (
    ComboRatingError,
    append_combo_ratings,
    combo_ratings_path,
    make_rating,
    ranked,
    rating_stats,
    scan_combo_ratings,
)
from ghostbreak.patterns.store import PatternNotFound, PatternStore, PatternStoreError
from ghostbreak.project import custom_bank
from ghostbreak.project.bank import AUDIO_TRACK_COUNT, MICRO_BASE, MICRO_SIZE, _audio_offset
from ghostbreak.project.card import CardWriteError
from ghostbreak.project.custom_bank import (
    BankEntry,
    CustomBankError,
    arrange_entries,
    plan_custom_bank,
    write_custom_bank,
)
from ghostbreak.project.preflight import Expectations, check_set
from ghostbreak.project.samplelocks import get_sample_lock
from ghostbreak.rpc import RpcServer
from ghostbreak.rpc import server as rpc_server
from ghostbreak.rpc.errors import INVALID_PARAMS, KIT_NOT_FOUND, PATTERN_NOT_FOUND, STORE_ERROR

CORE = ("kick", "snare", "hat", "perc")
PATTERN_SIZE = 36_588


def _kit(app_data: Path, kit_id: str, *, base: float = 100, roles: tuple[str, ...] = CORE):
    folder = app_data / "kits" / kit_id
    (folder / "samples").mkdir(parents=True)
    for index, role in enumerate(roles):
        pcm = (sine(44100, base * (index + 1), 0.02, 0.5) * 32767).astype(np.int16)
        write_pcm_wav(folder / "samples" / f"{role}.wav", pcm, 44100)
    (folder / "kit.json").write_text(
        json.dumps({"name": kit_id.upper(), "samples": {r: {"path": f"samples/{r}.wav"} for r in roles}})
    )
    return load_stored_kit(folder)


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture()
def app(tmp_path: Path) -> Path:
    folder = tmp_path / "app"
    folder.mkdir()
    return folder


@pytest.fixture()
def card(tmp_path: Path) -> Path:
    folder = tmp_path / "volume" / "card"
    folder.mkdir(parents=True)
    return folder


class TestStore:
    def test_save_list_load(self, app: Path) -> None:
        store = PatternStore(app)
        assert store.list().patterns == ()
        family = generate_family("dnb", subgenre="roller", seed=4)
        store.save(reversed(family.patterns))
        for doc in family.patterns:
            assert (app / "patterns" / doc.id / "pattern.json").is_file()
            assert store.load(doc.id).document == doc
        (group,) = store.list().families()
        assert [p.document for p in group.patterns] == list(family.patterns)
        assert group.summary()["count"] == 4 and group.summary()["subgenre"] == "roller"
        assert store.load(family.patterns[0].id).summary()["name"] == "DNB-ROLLER-4_A"

    def test_saving_again_keeps_the_first_date(self, app: Path, monkeypatch) -> None:
        store = PatternStore(app)
        docs = generate_family("house", seed=1).patterns
        (first, *_) = store.save(docs)
        monkeypatch.setattr("ghostbreak.patterns.store.utc_timestamp", lambda: "2099-01-01T00:00:00+00:00")
        assert store.save(docs)[0].created_at == first.created_at
        assert len(store.list().patterns) == 4

    def test_delete_one_and_family(self, app: Path) -> None:
        store = PatternStore(app)
        keep, drop = generate_family("techno", seed=1), generate_family("techno", seed=2)
        store.save((*keep.patterns, *drop.patterns))
        store.delete(drop.patterns[0].id)
        assert not (app / "patterns" / drop.patterns[0].id).exists()
        assert len(store.delete_family(drop.family_id)) == 3
        assert {p.document.id for p in store.list().patterns} == {d.id for d in keep.patterns}
        with pytest.raises(PatternNotFound):
            store.delete_family(drop.family_id)
        with pytest.raises(PatternNotFound):
            store.delete(drop.patterns[0].id)

    @pytest.mark.parametrize("bad", ["", "..", "../kits", "A" * 64, "a" * 63, None, 3])
    def test_ids_never_become_other_paths(self, app: Path, bad: Any) -> None:
        with pytest.raises(PatternStoreError, match="hex digest"):
            PatternStore(app).delete(bad)

    def test_symlinks_are_not_followed(self, app: Path, tmp_path: Path) -> None:
        store = PatternStore(app)
        (doc,) = generate_family("dnb", seed=1).patterns[:1]
        victim = tmp_path / "victim"
        victim.mkdir()
        (victim / "keep.txt").write_text("x")
        store.root.mkdir(parents=True)
        (store.root / doc.id).symlink_to(victim, target_is_directory=True)
        with pytest.raises(PatternNotFound):
            store.delete(doc.id)
        with pytest.raises(PatternStoreError):
            store.save([doc])
        assert [p.name for p in victim.iterdir()] == ["keep.txt"]

    def test_damaged_patterns_are_reported_and_deletable(self, app: Path) -> None:
        store = PatternStore(app)
        a, b, *_ = generate_family("dnb", seed=1).patterns
        store.save([a, b])
        path = app / "patterns" / a.id / "pattern.json"
        record = json.loads(path.read_text())
        record["document"]["bpm_hint"] += 1  # no longer matches its id
        path.write_text(json.dumps(record))
        (store.root / "notes.txt").write_text("not ours")
        listing = store.list()
        assert listing.unreadable == (a.id,)
        assert [p.pattern_id for p in listing.patterns] == [b.id]
        with pytest.raises(PatternStoreError) as caught:
            store.load(a.id)
        assert str(app) not in str(caught.value)
        store.delete(a.id)
        assert store.list().unreadable == ()

    def test_failed_save_leaves_nothing_new(self, app: Path, monkeypatch) -> None:
        from ghostbreak.patterns import store as module

        store = PatternStore(app)
        docs = generate_family("dnb", seed=1).patterns
        store.save(docs[:1])
        real, calls = module.write_json, []

        def flaky(*args: Any) -> Any:
            calls.append(1)
            if len(calls) == 3:
                raise OSError("disk full")
            return real(*args)

        monkeypatch.setattr(module, "write_json", flaky)
        with pytest.raises(OSError):
            store.save(docs)
        assert [p.pattern_id for p in store.list().patterns] == [docs[0].id]


class TestComboRatings:
    PATTERN = "a" * 64
    OTHER = "b" * 64

    def test_targets_stay_separate(self, app: Path) -> None:
        append_combo_ratings(
            [
                make_rating("pattern", 5, pattern_id=self.PATTERN),
                make_rating("kit", 2, kit_id="k1"),
                make_rating("combo", 3, pattern_id=self.PATTERN, kit_id="k1"),
            ],
            app,
        )
        append_combo_ratings([make_rating("combo", 4, pattern_id=self.PATTERN, kit_id="k1")], app)
        append_combo_ratings([make_rating("pattern", 4, pattern_id=self.OTHER)], app)
        stats = rating_stats(scan_combo_ratings(app).records)
        assert stats["pattern", self.PATTERN, None].mean == 5
        assert stats["kit", None, "k1"].mean == 2
        combo = stats["combo", self.PATTERN, "k1"]
        assert (combo.count, combo.mean, combo.latest) == (2, 3.5, 4)
        assert [row["pattern_id"] for row in ranked(stats, "pattern")] == [self.PATTERN, self.OTHER]

    @pytest.mark.parametrize(
        "args,kwargs",
        [
            (("pattern", 0), {"pattern_id": PATTERN}),
            (("pattern", 6), {"pattern_id": PATTERN}),
            (("pattern", 3.5), {"pattern_id": PATTERN}),
            (("pattern", True), {"pattern_id": PATTERN}),
            (("pattern", 3), {}),
            (("pattern", 3), {"pattern_id": PATTERN, "kit_id": "k"}),
            (("kit", 3), {"kit_id": "../k"}),
            (("combo", 3), {"pattern_id": PATTERN}),
            (("song", 3), {"pattern_id": PATTERN}),
            (("kit", 3), {"kit_id": "k", "notes": "x" * 1001}),
            (("kit", 3), {"kit_id": "k", "timestamp": "2026-01-01T00:00:00"}),
        ],
    )
    def test_bad_ratings(self, args: tuple, kwargs: dict) -> None:
        with pytest.raises(ComboRatingError):
            make_rating(*args, **kwargs)

    def test_corrupt_and_torn_lines_are_isolated(self, app: Path) -> None:
        append_combo_ratings([make_rating("kit", 5, kit_id="k1")], app)
        with combo_ratings_path(app).open("a") as handle:
            handle.write('{"schema":')
        append_combo_ratings([make_rating("kit", 1, kit_id="k1", notes="é")], app)
        scan = scan_combo_ratings(app)
        assert [r["rating"] for r in scan.records] == [5, 1]
        assert [e.line_no for e in scan.errors] == [2]

    def test_a_bad_record_writes_nothing(self, app: Path) -> None:
        good = make_rating("kit", 5, kit_id="k1")
        with pytest.raises(ComboRatingError):
            append_combo_ratings([good, {**good, "rating": 9}], app)
        assert not combo_ratings_path(app).exists()


class TestCustomBank:
    def test_families_are_kept_adjacent(self, app: Path) -> None:
        one, two = _kit(app, "k1"), _kit(app, "k2")
        a, b = generate_family("dnb", seed=1).patterns, generate_family("house", seed=1).patterns
        mixed = [BankEntry(a[2], one), BankEntry(b[0], one), BankEntry(a[0], two), BankEntry(b[1], one)]
        assert [e.pattern for e in arrange_entries(mixed)] == [a[0], a[2], b[0], b[1]]
        twice = [BankEntry(doc, kit) for doc in a[:2] for kit in (one, two)]
        assert [(e.pattern, e.kit) for e in arrange_entries(twice)] == [
            (a[0], one), (a[1], one), (a[0], two), (a[1], two),
        ]
        plan = plan_custom_bank(mixed)
        assert [slot["slot"] for slot in plan.to_dict()["slots"]] == ["A01", "A02", "A03", "A04"]
        assert "families-grouped" in {issue.code for issue in plan.issues}

    def test_full_bank_passes_preflight(self, app: Path, card: Path) -> None:
        kit = _kit(app, "k1")
        (card.parent / "BACKUP").mkdir()
        (card.parent / "BACKUP" / "keep.txt").write_text("mine")
        (card / "OLD").mkdir()
        before = {**_tree(card.parent), **_tree(app)}
        docs = [d for g in ("dnb", "jungle", "techno", "house") for d in generate_family(g, seed=2).patterns]
        plan = plan_custom_bank([BankEntry(doc, kit) for doc in docs], bpm=170)
        result = write_custom_bank(plan, card, "CUSTOM", "BANK")
        report = check_set(result.written.set_dir, expect=Expectations(patterns=16, bpm=170))
        assert report.listing == report.project == []
        after = {**_tree(card.parent), **_tree(app)}
        assert {k: v for k, v in after.items() if not k.startswith("card/CUSTOM/")} == before
        assert [s.pool_path.stem for s in result.written.samples] == [
            "kick_kit01", "snare_kit01", "hat_kit01_", "perc_kit01",
        ]
        assert not any(s.processing.to_dict().get("pad_leading") for s in result.written.samples)
        assert all(s.byte_copied for s in result.written.samples)

    def test_fill_conditions_never_reach_the_bank(self, app: Path, card: Path) -> None:
        """The written bank equals one built from the FILL-off rhythm, and says so."""

        kit = _kit(app, "k1")
        docs = generate_family("jungle", seed=3, count=8).patterns
        plan = plan_custom_bank([BankEntry(doc, kit) for doc in docs])
        (warning,) = [i for i in plan.issues if i.code == "fill-conditions-not-written"]
        assert warning.level == "warning" and "#110" in warning.message and len(warning.slots) == 8
        assert plan.ready
        assert all(s["fill_trigs"] and s["not_fill_trigs"] for s in plan.to_dict()["slots"])

        def plain(doc: PatternDocument) -> PatternDocument:
            kept = {t.index: [replace(s, trig_condition=None) for s in t.steps if s.plays()] for t in doc.tracks}
            order = {seq: i for i, seq in enumerate(sorted(s.seq for steps in kept.values() for s in steps))}
            tracks = tuple(
                replace(t, steps=tuple(replace(s, seq=order[s.seq]) for s in kept[t.index]))
                for t in doc.tracks if kept[t.index]
            )
            return replace(doc, tracks=tracks)

        unconditional = plan_custom_bank([BankEntry(plain(doc), kit) for doc in docs])
        assert "fill-conditions-not-written" not in {i.code for i in unconditional.issues}
        with_fill = write_custom_bank(plan, card, "ONE", "BANK").written.project_dir
        without = write_custom_bank(unconditional, card, "TWO", "BANK").written.project_dir
        data = (with_fill / "bank01.work").read_bytes()
        assert data == (without / "bank01.work").read_bytes()
        # The micro record is where a condition is suspected to live (#19, #110).
        for pattern in range(16):
            for track in range(AUDIO_TRACK_COUNT):
                start = _audio_offset(pattern, track) + MICRO_BASE
                assert data[start : start + MICRO_SIZE] == bytes(MICRO_SIZE)

    def test_single_pattern_bank(self, app: Path, card: Path) -> None:
        plan = plan_custom_bank([BankEntry(generate_family("house", seed=1).patterns[0], _kit(app, "k1"))])
        assert write_custom_bank(plan, card, "ONE", "BANK").written.set_dir.is_dir()

    def test_each_pattern_plays_its_own_kit(self, app: Path, card: Path) -> None:
        one, two = _kit(app, "k1", roles=("kick", "snare", "hat")), _kit(app, "k2", base=130)
        docs = generate_family("techno", seed=1, count=5).patterns
        kits = [one, two, two, one, two]
        plan = plan_custom_bank([BankEntry(d, k) for d, k in zip(docs, kits, strict=True)])
        codes = {issue.code: issue for issue in plan.issues}
        assert codes["sample-locks-pending"].level == "warning"
        assert codes["silent-tracks"].slots == ("A04",)
        flex = {row["slot"]: (row["kit_id"], row["file"]) for row in plan.to_dict()["flex_slots"]}
        result = write_custom_bank(plan, card, "MIX", "BANK")
        data = bytearray((result.written.project_dir / "bank01.work").read_bytes())
        defaults = {0: 1, 1: 2, 2: 3, 3: 7}
        checked = 0
        for index, (doc, kit) in enumerate(zip(docs, kits, strict=True)):
            for track in doc.tracks:
                for step in track.steps:
                    if not step.plays() or track.index not in kit.track_files():
                        continue
                    slot = get_sample_lock(data, index, track.index, step.step) or defaults[track.index]
                    assert flex[slot] == (kit.kit_id, f"{CORE[track.index]}.wav")
                    checked += 1
        assert checked == sum(slot["trigs_written"] for slot in plan.to_dict()["slots"])
        # Pattern-to-Part links stay at Part 1: switching is unverified.
        assert all(data[22 + i * PATTERN_SIZE + 0x8EE7] == 0 for i in range(16))

    def test_micro_timing_is_opt_in(self, app: Path, card: Path) -> None:
        kit = _kit(app, "k1")
        docs = generate_family("jungle", seed=1, groove_intensity=1.0).patterns
        entries = [BankEntry(doc, kit) for doc in docs]
        off, on = plan_custom_bank(entries), plan_custom_bank(entries, micro_timing=True)
        assert "micro-timing-not-written" in {i.code for i in off.issues}
        assert "micro-timing-unverified" in {i.code for i in on.issues}
        banks = [
            (write_custom_bank(plan, card, name, "BANK").written.project_dir / "bank01.work").read_bytes()
            for plan, name in ((off, "OFF"), (on, "ON"))
        ]
        start = _audio_offset(0, 2) + MICRO_BASE
        assert banks[0][start : start + MICRO_SIZE] == bytes(MICRO_SIZE)
        assert banks[1][start : start + MICRO_SIZE] != bytes(MICRO_SIZE)

    def test_blockers(self, app: Path, card: Path) -> None:
        kit = _kit(app, "k1")
        doc = generate_family("dnb", seed=1).patterns[0]

        def codes(changed: PatternDocument) -> set[str]:
            plan = plan_custom_bank([BankEntry(changed, kit)])
            assert not plan.ready
            with pytest.raises(CustomBankError):
                write_custom_bank(plan, card, "NOPE", "BANK")
            return {i.code for i in plan.issues if i.level == "error"}

        def first(**change: Any) -> PatternDocument:
            track = doc.tracks[0]
            return replace(
                doc,
                tracks=(replace(track, steps=(replace(track.steps[0], **change), *track.steps[1:])), *doc.tracks[1:]),
            )

        assert codes(first(trig_condition="50%")) == {"unsupported-condition"}
        assert codes(first(trig_count=2)) == {"unsupported-trigs"}
        assert codes(first(locks={"pitch": 3})) == {"unsupported-trigs"}
        kicks = doc.tracks[0].steps
        assert codes(first(step=kicks[1].step)) == {"stacked-trigs"}
        assert codes(replace(doc, tracks=(replace(doc.tracks[0], steps=(Step(1, 100, 0),)),))) == {
            "missing-core-trigs"
        }
        assert "length" in codes(
            PatternDocument("house", 120, tuple(replace(t, steps=(Step(1, 100, i),)) for i, t in enumerate(doc.tracks[:3])), length=16)
        )
        assert list(card.iterdir()) == []

    def test_budget_and_limits(self, app: Path) -> None:
        kit = _kit(app, "k1")
        doc = generate_family("dnb", seed=1).patterns[0]
        plan = plan_custom_bank([BankEntry(doc, kit)], flex_ram_budget_mb=0.001)
        assert not plan.ready and plan.flex_ram is None
        for entries in ([], [BankEntry(doc, kit)] * 17):
            with pytest.raises(ValueError, match="1 to 16"):
                plan_custom_bank(entries)
        with pytest.raises(ValueError, match="bpm"):
            plan_custom_bank([BankEntry(doc, kit)], bpm=20)

    def test_existing_sets_and_the_library_are_never_written(self, app: Path, card: Path) -> None:
        plan = plan_custom_bank([BankEntry(generate_family("dnb", seed=1).patterns[0], _kit(app, "k1"))])
        write_custom_bank(plan, card, "SET", "BANK")
        before = _tree(card)
        with pytest.raises(CardWriteError, match="existing"):
            write_custom_bank(plan, card, "set", "BANK")
        with pytest.raises(CardWriteError, match="kit library"):
            write_custom_bank(plan, app / "kits", "SET", "BANK")
        assert _tree(card) == before

    def test_a_set_that_fails_preflight_is_removed(self, app: Path, card: Path, monkeypatch) -> None:
        plan = plan_custom_bank([BankEntry(generate_family("dnb", seed=1).patterns[0], _kit(app, "k1"))])
        real = custom_bank.check_set

        def failing(*args: Any, **kwargs: Any) -> Any:
            report = real(*args, **kwargs)
            report.project.append("broken")
            return report

        monkeypatch.setattr(custom_bank, "check_set", failing)
        with pytest.raises(CustomBankError, match="broken"):
            write_custom_bank(plan, card, "SET", "BANK")
        assert list(card.iterdir()) == []


@pytest.fixture()
def server(tmp_path: Path, app: Path) -> RpcServer:
    return RpcServer(cache_dir=tmp_path / "cache", app_data=app)


def _raw(server: RpcServer, method: str, **params: Any) -> dict[str, Any]:
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    return json.loads(server.handle_line(line) or "")


def _call(server: RpcServer, method: str, **params: Any) -> dict[str, Any]:
    response = _raw(server, method, **params)
    assert "error" not in response, response
    return response["result"]


def _code(server: RpcServer, method: str, **params: Any) -> int:
    return _raw(server, method, **params)["error"]["code"]


class TestRpc:
    def test_whole_journey(self, server: RpcServer, app: Path, card: Path) -> None:
        _kit(app, "k1")
        made = _call(server, "patterns.generate_family", genre="DnB", subgenre="liquid", seed=9, name="RAIN")
        ids = [doc["id"] for doc in made["patterns"]]
        assert made["saved"] and made["family"]["count"] == 4

        listed = _call(server, "patterns.list")
        assert [p["pattern_id"] for p in listed["families"][0]["patterns"]] == ids
        got = _call(server, "patterns.get", pattern_id=ids[3])
        assert got["pattern"] == made["patterns"][3] and got["name"] == "RAIN_D"

        normal = _call(server, "patterns.audition", pattern_id=ids[0], kit_id="k1")
        filled = _call(server, "patterns.audition", pattern_id=ids[0], kit_id="k1", fill_active=True)
        synth = _call(server, "patterns.audition", pattern_id=ids[0])
        assert len({normal["sha256"], filled["sha256"], synth["sha256"]}) == 3
        assert normal["kit_id"] == "k1" and synth["kit_id"] is None
        assert Path(normal["path"]).is_file()
        direct = _call(server, "pattern.render", pattern=got["pattern"], kit_id="k1", fill_last_bar=True)
        assert direct["fill_last_bar"] is True

        rated = _call(
            server, "combo.rate", pattern_id=ids[0], kit_id="k1", pattern_rating=4, kit_rating=5, combo_rating=2
        )
        assert rated["recorded"] == 3
        assert [rated[key]["mean"] for key in ("pattern", "kit", "combo")] == [4, 5, 2]

        slots = [{"family_id": made["family"]["family_id"]}]
        plan = _call(server, "banks.preview_plan", slots=slots, kit_id="k1")
        assert plan["ready"] and plan["pad_leading"] is False
        assert "fill-conditions-not-written" in {i["code"] for i in plan["issues"]}
        built = _call(
            server, "banks.build", slots=slots, kit_id="k1", card=str(card), set_name="RAIN", project_name="ONE"
        )
        assert built["preflight"]["passed"] and built["plan"] == plan
        assert Path(built["project_dir"], "bank01.work").is_file()

        assert _call(server, "patterns.delete", pattern_id=ids[0])["deleted"] == [ids[0]]
        family_id = made["family"]["family_id"]
        assert _call(server, "patterns.delete", family_id=family_id)["count"] == 3
        assert _call(server, "patterns.list")["total"] == 0

    def test_generate_without_saving(self, server: RpcServer, app: Path) -> None:
        assert _call(server, "patterns.generate_family", genre="house", save=False)["saved"] is False
        assert not (app / "patterns").exists()

    def test_list_filters_and_sorting(self, server: RpcServer, app: Path) -> None:
        for kit_id in ("k1", "k2"):
            _kit(app, kit_id)
        dnb = _call(server, "patterns.generate_family", genre="dnb", name="ZED", count=2)["patterns"]
        house = _call(server, "patterns.generate_family", genre="house", subgenre="deep", name="ABE", count=2)["patterns"]
        _call(server, "combo.rate", pattern_id=dnb[1]["id"], pattern_rating=5)
        _call(server, "combo.rate", pattern_id=house[0]["id"], pattern_rating=2)
        _call(server, "combo.rate", pattern_id=house[0]["id"], kit_id="k2", combo_rating=5)

        def flat(**params: Any) -> list[str]:
            return [p["pattern_id"] for p in _call(server, "patterns.list", group="flat", **params)["patterns"]]

        assert flat(genre="house") == [doc["id"] for doc in house]
        assert flat(genre="house", subgenre="tech") == []
        assert flat(sort="rating")[:2] == [dnb[1]["id"], house[0]["id"]]
        assert flat(sort="rating", kit_id="k2")[0] == house[0]["id"]
        assert flat(min_rating=3) == [dnb[1]["id"]]
        assert flat(min_rating=3, kit_id="k2") == [house[0]["id"]]
        families = _call(server, "patterns.list", sort="name")["families"]
        assert [f["name"] for f in families] == ["ABE", "ZED"]
        families = _call(server, "patterns.list", sort="rating")["families"]
        assert [f["mean_rating"] for f in families] == [5, 2]

    def test_ratings_query(self, server: RpcServer, app: Path) -> None:
        for kit_id in ("k1", "k2"):
            _kit(app, kit_id)
        a, b = (d["id"] for d in _call(server, "patterns.generate_family", genre="dnb", count=2)["patterns"])
        for pattern_id, kit_id, stars in ((a, "k1", 5), (a, "k2", 1), (b, "k1", 3)):
            _call(server, "combo.rate", pattern_id=pattern_id, kit_id=kit_id, combo_rating=stars)
        _call(server, "combo.rate", kit_id="k1", kit_rating=4)
        _call(server, "combo.rate", pattern_id=b, pattern_rating=4)
        everything = _call(server, "combo.ratings")
        assert everything["total"] == 5 and [c["mean"] for c in everything["combos"]] == [5, 3, 1]
        only_a = _call(server, "combo.ratings", pattern_id=a)
        assert [c["kit_id"] for c in only_a["combos"]] == ["k1", "k2"]
        assert only_a["patterns"] == only_a["kits"] == []
        only_k1 = _call(server, "combo.ratings", kit_id="k1")
        assert len(only_k1["combos"]) == 2 and len(only_k1["kits"]) == 1 and only_k1["patterns"] == []
        pair = _call(server, "combo.ratings", pattern_id=b, kit_id="k1")
        assert pair["total"] == 3

    def test_errors(self, server: RpcServer, app: Path, card: Path) -> None:
        _kit(app, "k1")
        made = _call(server, "patterns.generate_family", genre="dnb")
        pid = made["patterns"][0]["id"]
        missing = "0" * 64
        slot = {"pattern_id": pid, "kit_id": "k1"}
        build = {"slots": [slot], "set_name": "S", "project_name": "P"}
        for method, params, code in (
            ("patterns.get", {"pattern_id": missing}, PATTERN_NOT_FOUND),
            ("patterns.delete", {"pattern_id": missing}, PATTERN_NOT_FOUND),
            ("patterns.delete", {"family_id": "nope"}, PATTERN_NOT_FOUND),
            ("patterns.audition", {"pattern_id": pid, "kit_id": "nope"}, KIT_NOT_FOUND),
            ("combo.rate", {"kit_id": "nope", "kit_rating": 3}, KIT_NOT_FOUND),
            ("banks.preview_plan", {"slots": [{**slot, "kit_id": "nope"}]}, KIT_NOT_FOUND),
            ("patterns.get", {"pattern_id": "../../etc"}, INVALID_PARAMS),
            ("patterns.delete", {}, INVALID_PARAMS),
            ("patterns.delete", {"pattern_id": pid, "family_id": "x"}, INVALID_PARAMS),
            ("patterns.generate_family", {"genre": "polka"}, INVALID_PARAMS),
            ("patterns.generate_family", {"genre": "dnb", "count": 99}, INVALID_PARAMS),
            ("patterns.list", {"group": "x"}, INVALID_PARAMS),
            ("patterns.list", {"subgenre": "deep"}, INVALID_PARAMS),
            ("patterns.audition", {"pattern_id": pid, "kit": {}, "kit_id": "k1"}, INVALID_PARAMS),
            ("patterns.audition", {"pattern_id": pid, "kit_id": "../k1"}, INVALID_PARAMS),
            ("patterns.audition", {"pattern_id": pid, "fill_active": 1}, INVALID_PARAMS),
            ("combo.rate", {"pattern_id": pid}, INVALID_PARAMS),
            ("combo.rate", {"pattern_id": pid, "combo_rating": 3}, INVALID_PARAMS),
            ("combo.rate", {"pattern_id": pid, "pattern_rating": 6}, INVALID_PARAMS),
            ("banks.preview_plan", {"slots": []}, INVALID_PARAMS),
            ("banks.preview_plan", {"slots": [{"pattern_id": pid}]}, INVALID_PARAMS),
            ("banks.preview_plan", {"slots": [{"kit_id": "k1"}]}, INVALID_PARAMS),
            ("banks.preview_plan", {"slots": [slot] * 17}, INVALID_PARAMS),
            ("banks.build", {**build, "card": str(card / "none")}, INVALID_PARAMS),
            ("banks.build", {**build, "card": str(app)}, INVALID_PARAMS),
            ("banks.build", {**build, "card": str(card), "set_name": "../S"}, INVALID_PARAMS),
        ):
            assert _code(server, method, **params) == code, (method, params)
        assert list(card.iterdir()) == []
        assert not combo_ratings_path(app).exists()

    def test_disk_errors_do_not_leak_paths(self, server: RpcServer, app: Path) -> None:
        (app / "patterns").write_text("a file where the folder should be")
        response = _raw(server, "patterns.generate_family", genre="dnb")
        assert response["error"]["code"] == STORE_ERROR
        assert str(app) not in json.dumps(response)

    def test_library_folder_setting(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("GHOSTBREAK_APP_DATA", str(tmp_path / "env"))
        _call(RpcServer(cache_dir=tmp_path / "c"), "patterns.generate_family", genre="dnb")
        assert len(list((tmp_path / "env" / "patterns").iterdir())) == 4
        args = rpc_server.build_parser().parse_args(["--app-data", str(tmp_path / "flag")])
        assert args.app_data == tmp_path / "flag"

    def test_nothing_private_is_logged(self, server: RpcServer, app: Path, card: Path) -> None:
        _kit(app, "k1")
        stream = io.StringIO()
        rpc_server.configure_logging(stream)
        made = _call(server, "patterns.generate_family", genre="dnb", name="SECRET")
        slots = [{"family_id": made["family"]["family_id"], "kit_id": "k1"}]
        _call(server, "banks.build", slots=slots, card=str(card), set_name="SECRETSET", project_name="P")
        assert "banks.build" in stream.getvalue()
        assert "SECRET" not in stream.getvalue() and str(card) not in stream.getvalue()
