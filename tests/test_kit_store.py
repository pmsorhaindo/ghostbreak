"""Sample sources, the read-only scanner and the app-data kit store (#147)."""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

import pytest

from ghostbreak.appdata import default_app_data, resolve_app_data, write_json
from ghostbreak.kits import build_kits, kit_id, load_preset, load_presets, solve, store
from ghostbreak.kits.manifest import CORE_ROLES
from ghostbreak.kits.presets import STYLES
from ghostbreak.kits.store import (
    KitNotFound,
    StaleLibrary,
    delete_kit,
    evaluate_stored,
    generate_kits,
    get_kit,
    list_kits,
    rename_kit,
)
from ghostbreak.kits.subgenres import (
    GENRES,
    SUBGENRES,
    _parse_subgenre,
    all_targets,
    genre_tree,
    resolve_target,
)
from ghostbreak.samples import sources
from ghostbreak.samples.sources import (
    SampleSource,
    classify_path,
    discover_sources,
    is_loop_path,
    load_library,
    load_sources,
    parse_source,
    save_sources,
    scan_sources,
)
from kit_library import scanned, snapshot, write_library, write_voice

ROOT = Path(__file__).resolve().parents[1]


class TestTaxonomy:
    def test_genres_and_subgenres(self) -> None:
        assert GENRES == ("dnb", "jungle", "techno", "house")
        assert [len(SUBGENRES[genre]) for genre in GENRES] == [6, 4, 5, 6]
        assert len(all_targets()) == 4 + 21
        assert len({target.key for target in all_targets()}) == 25

    def test_base_presets_are_the_parent_presets(self) -> None:
        assert STYLES == ("DnB", "jungle", "house", "groovier techno")
        parents = {resolve_target(genre).style: resolve_target(genre).preset for genre in GENRES}
        assert parents == load_presets()

    def test_every_shipped_file_is_listed(self) -> None:
        folder = ROOT / "src/ghostbreak/kits/folklore/subgenres"
        listed = {t.key for t in all_targets() if t.subgenre}
        assert {path.stem for path in folder.glob("*.json")} == listed

    def test_subgenres_are_distinct_and_keep_the_parent_style(self) -> None:
        for genre in GENRES:
            targets = all_targets(genre)
            assert {target.style for target in targets} == {targets[0].style}
            bodies = {json.dumps(t.preset.to_json()["targets"], sort_keys=True) for t in targets}
            assert len(bodies) == len(targets)
        for target in all_targets():
            assert set(target.preset.targets) == set(CORE_ROLES)
            assert {"style_fit", "cohesion", "pack_bonus", "masking"} == set(target.preset.weights)

    @pytest.mark.parametrize(
        ("genre", "subgenre", "key"),
        [
            ("dnb", None, "dnb"),
            ("DnB", "Jump-up", "dnb-jump_up"),
            ("dnb", "Minimal / deep", "dnb-minimal_deep"),
            ("groovier techno", "peak time", "techno-peak_time"),
            ("House", "garage_ukg", "house-garage_ukg"),
        ],
    )
    def test_resolve_accepts_labels_and_styles(self, genre, subgenre, key) -> None:
        assert resolve_target(genre, subgenre).key == key

    @pytest.mark.parametrize(
        ("genre", "subgenre"), [("trance", None), (None, None), ("dnb", "deep"), ("dnb", 3)]
    )
    def test_resolve_rejects_unknown(self, genre, subgenre) -> None:
        with pytest.raises(ValueError, match="unknown"):
            resolve_target(genre, subgenre)

    def test_tree_is_json(self) -> None:
        tree = genre_tree()
        assert json.loads(json.dumps(tree)) == tree
        assert [entry["subgenre"] for entry in tree[0]["subgenres"]] == list(SUBGENRES["dnb"])

    @pytest.mark.parametrize(
        "change",
        [
            {"genre": "house"},
            {"bpm": 0},
            {"label": ""},
            {"style": "house"},
            {"targets": {"kick": {"band_sub": {"lo": 1, "hi": 2, "source": "folklore"}}}},
        ],
    )
    def test_malformed_preset_is_rejected(self, change) -> None:
        folder = ROOT / "src/ghostbreak/kits/folklore/subgenres"
        raw = json.loads((folder / "dnb-liquid.json").read_text())
        assert _parse_subgenre(raw, "dnb", "liquid") == resolve_target("dnb", "liquid")
        with pytest.raises(ValueError):
            _parse_subgenre({**raw, **change}, "dnb", "liquid")

    def test_unknown_descriptor_is_rejected(self) -> None:
        folder = ROOT / "src/ghostbreak/kits/folklore/subgenres"
        raw = json.loads((folder / "dnb-liquid.json").read_text())
        raw["targets"]["kick"]["loudnes"] = {"lo": 1, "hi": 2, "source": "folklore"}
        with pytest.raises(ValueError, match="loudnes"):
            _parse_subgenre(raw, "dnb", "liquid")

    def test_json_is_packaged(self) -> None:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text())
        patterns = data["tool"]["setuptools"]["package-data"]["ghostbreak"]
        assert "kits/folklore/subgenres/*.json" in patterns


class TestAppData:
    def test_order_of_precedence(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("GHOSTBREAK_APP_DATA", str(tmp_path / "env"))
        assert resolve_app_data(tmp_path / "given") == tmp_path / "given"
        assert resolve_app_data() == tmp_path / "env"
        monkeypatch.delenv("GHOSTBREAK_APP_DATA")
        assert resolve_app_data() == default_app_data().resolve()
        assert list(tmp_path.iterdir()) == []

    def test_write_json_is_private_and_refuses_symlinks(self, tmp_path) -> None:
        path = write_json(tmp_path / "a.json", {"a": 1})
        assert path.stat().st_mode & 0o077 == 0
        link = tmp_path / "b.json"
        link.symlink_to(path)
        with pytest.raises(ValueError, match="symlink"):
            write_json(link, {})
        assert json.loads(path.read_text()) == {"a": 1}


class TestSourceConfig:
    def test_discovery_reports_only_existing_folders(self, tmp_path) -> None:
        home, shared = tmp_path / "home", tmp_path / "shared"
        (home / "Splice/sounds").mkdir(parents=True)
        (home / "Documents/Native Instruments").mkdir(parents=True)
        (shared / "Synthetic Library").mkdir(parents=True)
        (shared / "Other").mkdir()
        before = snapshot(tmp_path)
        found = discover_sources(home, shared)
        assert [source.label for source in found] == [
            "Splice",
            "Native Instruments",
            "Synthetic Library",
        ]
        assert snapshot(tmp_path) == before
        assert discover_sources(tmp_path / "nobody", tmp_path / "nowhere") == []

    def test_save_and_load(self, tmp_path) -> None:
        roots = [
            parse_source(str(tmp_path / "a")),
            parse_source({"path": str(tmp_path / "b"), "label": "B", "enabled": False}),
        ]
        save_sources(roots, tmp_path / "app")
        assert load_sources(tmp_path / "app") == roots
        assert roots[0].label == "a" and not roots[0].available
        assert load_sources(tmp_path / "other") == []

    def test_home_is_expanded(self) -> None:
        assert parse_source("~/Samples").path == Path.home() / "Samples"

    @pytest.mark.parametrize(
        "raw",
        ["relative/path", "", 5, {"label": "x"}, {"path": "/a", "enabled": 1}, {"path": "/a", "x": 1}],
    )
    def test_bad_roots_are_rejected(self, raw) -> None:
        with pytest.raises(ValueError):
            parse_source(raw)

    def test_unsafe_root_sets_are_rejected(self, tmp_path) -> None:
        app = tmp_path / "app"
        source = SampleSource(tmp_path / "a", "a")
        for roots in ([source, source], [parse_source("/")], [SampleSource(app / "kits", "k")]):
            with pytest.raises(ValueError):
                save_sources(roots, app)
        assert not app.exists()

    def test_corrupt_config_is_an_error(self, tmp_path) -> None:
        (tmp_path / sources.SOURCES_FILE).write_text('{"roots": []}')
        with pytest.raises(ValueError):
            load_sources(tmp_path)


class TestNames:
    @pytest.mark.parametrize(
        ("path", "loop"),
        [
            ("Pack/One Shots/kick_01.wav", False),
            ("Pack/Drum Loops/top_01.wav", True),
            ("Loops & One Shots/One-Shots/kick.wav", False),
            ("Loops & One Shots/Loops/kick.wav", True),
            ("Pack/One Shots/kick_loop.wav", True),
            ("Pack/Loops/snare one shot.wav", False),
            ("Pack/Kicks/perc_128bpm.wav", True),
            ("Pack/Stems/drums.wav", True),
            ("Breakbeat Pack/Snares/break_snare.wav", False),
        ],
    )
    def test_loop_names(self, path, loop) -> None:
        assert is_loop_path(path) is loop

    @pytest.mark.parametrize(
        ("path", "label"),
        [
            ("Pack/Kicks/01.wav", "kick"),
            ("Snare Tools/One Shots/kick_01.wav", "kick"),
            ("Pack/Hats/ABC_kick_snare_layer.wav", "hat"),
            ("Pack/KickDrum01.wav", "kick"),
            ("Pack/openhat_3.wav", "hat"),
            ("Pack/Claps/x.wav", "perc"),
            ("Pack/Synth/pad.wav", "other"),
        ],
    )
    def test_classes(self, path, label) -> None:
        assert classify_path(path) == label


class TestScan:
    def test_keeps_one_shots_and_never_touches_sources(self, tmp_path) -> None:
        root = write_library(tmp_path / "library", seeds=2)
        extras = root / "Loops & One Shots"
        write_voice(extras / "One Shots" / "snare_90.aif", "snare", 90, "bright-clean")
        write_voice(extras / "Loops" / "kick_01.wav", "kick", 91, "bright-clean")
        write_voice(extras / "One Shots" / "kick_long.wav", "kick", 92, "bright-clean", repeats=8)
        write_voice(extras / "One Shots" / "kick_twice.wav", "snare", 93, "bright-clean", repeats=2)
        write_voice(extras / "One Shots" / "zap.wav", "rim", 94, "bright-clean")
        (extras / "One Shots" / "kick_broken.wav").write_bytes(b"RIFF not really")
        (extras / "One Shots" / "._kick_01.wav").write_bytes(b"resource fork")
        (extras / "One Shots" / "kick_link.wav").symlink_to(extras / "Loops" / "kick_01.wav")
        before = snapshot(root)
        for path in root.rglob("*"):
            if not path.is_symlink():
                path.chmod(0o555 if path.is_dir() else 0o444)
        locked = snapshot(root)
        app = tmp_path / "app"
        save_sources([SampleSource(root, "Library")], app)
        try:
            result = scan_sources(app)
            assert snapshot(root) == locked
        finally:
            for path in root.rglob("*"):
                if not path.is_symlink():
                    path.chmod(0o755 if path.is_dir() else 0o644)
        assert {k: v[:2] for k, v in snapshot(root).items()} == {
            k: v[:2] for k, v in before.items()
        }

        rejected = dict(result.rejected)
        assert rejected["loop_name"] == 1
        assert rejected["unclassified"] == 1
        assert rejected["duration"] == 1
        assert rejected["multi_onset"] == 1
        assert rejected["unreadable"] == 1
        assert set(result.one_shots) == set(CORE_ROLES)
        assert any(row["path"].endswith("snare_90.aif") for row in load_library(app))
        assert result.remaining == 0 and result.to_dict()["complete"] is True

    def test_limit_spreads_and_resumes(self, tmp_path) -> None:
        app = tmp_path / "app"
        save_sources([SampleSource(write_library(tmp_path / "lib", 2), "L")], app)
        first = scan_sources(app, limit=8)
        assert (first.measured, first.reused, first.remaining) == (8, 0, 16)
        assert {row["class"] for row in first.rows} == set(CORE_ROLES)
        second = scan_sources(app, limit=100)
        assert (second.measured, second.reused, second.remaining) == (16, 8, 0)
        third = scan_sources(app)
        assert (third.measured, third.reused) == (0, 24)
        assert third.rows == second.rows

    def test_changed_and_removed_files_are_noticed(self, tmp_path) -> None:
        app, root, first = scanned(tmp_path, 2)
        kicks = sorted(root.rglob("kick_*.wav"))
        write_voice(kicks[0], "kick", 50, "bright-clean")
        kicks[1].unlink()
        second = scan_sources(app)
        assert second.measured == 1
        assert len(second.rows) == len(first.rows) - 1

    def test_duplicates_and_nested_roots_count_once(self, tmp_path) -> None:
        app, root, first = scanned(tmp_path, 2)
        shutil.copytree(root / "dark-lofi pack", tmp_path / "copy" / "pack")
        save_sources(
            [
                SampleSource(root, "L"),
                SampleSource(root / "dark-lofi pack", "nested"),
                SampleSource(tmp_path / "copy", "copy"),
            ],
            app,
        )
        assert scan_sources(app).one_shots == first.one_shots

    def test_app_data_inside_a_root_is_skipped(self, tmp_path) -> None:
        root = write_library(tmp_path / "library", 2)
        app = root / "app"
        save_sources([SampleSource(root, "L")], app)
        first = scan_sources(app)
        generate_kits(app, "house")
        assert len(scan_sources(app).rows) == len(first.rows)

    def test_offline_root_keeps_its_rows_but_is_not_used(self, tmp_path) -> None:
        app, root, first = scanned(tmp_path, 2)
        root.rename(tmp_path / "unplugged")
        second = scan_sources(app)
        assert second.rows == first.rows
        assert second.roots[0]["available"] is False
        assert load_library(app) == []
        with pytest.raises(ValueError, match="no one-shots"):
            generate_kits(app, "house")
        (tmp_path / "unplugged").rename(root)
        assert scan_sources(app).measured == 0
        assert load_library(app)

    def test_needs_an_enabled_root(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="no enabled"):
            scan_sources(tmp_path)
        save_sources([SampleSource(tmp_path / "a", "a", enabled=False)], tmp_path / "app")
        with pytest.raises(ValueError, match="no enabled"):
            scan_sources(tmp_path / "app")
        for limit in (0, True, 10**6):
            with pytest.raises(ValueError, match="limit"):
                scan_sources(tmp_path, limit=limit)


class TestGenerate:
    def test_folder_is_self_contained(self, tmp_path) -> None:
        app, root, _ = scanned(tmp_path)
        before = snapshot(root)
        result = generate_kits(app, "dnb", "liquid", seed=4, name="Night drive")
        assert snapshot(root) == before
        (kit,) = result.kits
        assert result.existing == frozenset()
        assert kit.folder == app / "kits" / kit.id
        assert (kit.name, kit.target.key) == ("Night drive", "dnb-liquid")
        assert set(CORE_ROLES) <= set(kit.sample_paths())
        assert sorted(p.name for p in kit.folder.iterdir()) == ["kit.json", "samples"]
        assert not [p for p in (app / "kits").iterdir() if p.name.startswith(".")]

        document = json.loads((kit.folder / "kit.json").read_text())
        assert document == kit.document
        assert {"seed", "created_at", "manifest", "evaluation", "scores"} <= set(document)
        assert document["pad_leading"] is False
        assert str(tmp_path) not in json.dumps(document)
        for role, sample in document["samples"].items():
            copied = (kit.folder / sample["path"]).read_bytes()
            assert copied == (root / sample["source"]["path"]).read_bytes()
            assert sample["path"].startswith(f"samples/{role}.")
        assert kit_id(kit.manifest()) == kit.id
        assert kit.damaged_roles() == []

    def test_same_request_reuses_the_kit(self, tmp_path) -> None:
        app, _, _ = scanned(tmp_path)
        (first,) = generate_kits(app, "house", "deep", seed=1, name="Keep").kits
        again = generate_kits(app, "house", "deep", seed=1, name="Other")
        assert again.existing == {first.id}
        assert again.kits[0].document == first.document
        assert len(list_kits(app)[0]) == 1

    def test_seeds_and_subgenres_vary_the_choice(self, tmp_path) -> None:
        app, _, _ = scanned(tmp_path, 4)
        def picks(sub, seed):
            (kit,) = generate_kits(app, "techno", sub, seed=seed).kits
            return tuple(kit.document["samples"][role]["sha256"] for role in CORE_ROLES)
        assert len({picks("minimal", seed) for seed in range(6)}) > 1
        assert picks("raw_industrial", 0) != picks("hypnotic_dub", 0)

    def test_count_makes_distinct_kits(self, tmp_path) -> None:
        app, _, _ = scanned(tmp_path, 4)
        result = generate_kits(app, "jungle", seed=2, count=3, name="Set")
        assert result.requested == 3
        assert 1 < len(result.kits) <= 3
        assert len({kit.id for kit in result.kits}) == len(result.kits)
        assert [kit.name for kit in result.kits] == [f"Set {i + 1}" for i in range(len(result.kits))]

    def test_every_target_generates(self, tmp_path) -> None:
        app, _, _ = scanned(tmp_path)
        for target in all_targets():
            (kit,) = generate_kits(app, target.genre, target.subgenre).kits
            assert kit.target == target
            assert 0 <= kit.fit_score <= 100
        assert len(list_kits(app)[0]) == 25

    def test_decay_gate_is_relaxed_and_reported(self, tmp_path) -> None:
        app, _, _ = scanned(tmp_path)
        assert generate_kits(app, "house", "deep").relaxed_gates == {}
        fast = generate_kits(app, "dnb", "neurofunk", tempo=300)
        assert "kick" in fast.relaxed_gates
        with pytest.raises(ValueError, match="ring too long"):
            generate_kits(app, "dnb", tempo=5000)

    def test_missing_role_is_named(self, tmp_path) -> None:
        app, root, _ = scanned(tmp_path, 2)
        for path in [*root.rglob("clap_*"), *root.rglob("rim_*")]:
            path.unlink()
        scan_sources(app)
        with pytest.raises(ValueError, match="no usable perc one-shots.*none have been scanned"):
            generate_kits(app, "house")

    def test_source_changed_since_scan(self, tmp_path) -> None:
        app, root, _ = scanned(tmp_path, 2)
        for path in root.rglob("kick_*.wav"):
            path.write_bytes(path.read_bytes() + b"\0\0")
        with pytest.raises(StaleLibrary, match="changed"):
            generate_kits(app, "house")
        for path in root.rglob("kick_*.wav"):
            path.unlink()
        with pytest.raises(StaleLibrary, match="cannot be read"):
            generate_kits(app, "house")
        assert list((app / "kits").iterdir()) == []

    @pytest.mark.parametrize(
        "options",
        [{"count": 0}, {"count": 9}, {"count": True}, {"name": " "}, {"name": "a\nb"},
         {"name": "x" * 121}, {"tempo": 0}, {"tempo": float("nan")}, {"seed": "1"}],
    )  # fmt: skip
    def test_bad_options(self, tmp_path, options) -> None:
        app, _, _ = scanned(tmp_path, 1)
        with pytest.raises((TypeError, ValueError)):
            generate_kits(app, "house", **options)
        assert not (app / "kits").exists()

    def test_unrelated_global_weights_are_ignored(self, tmp_path, monkeypatch) -> None:
        app, _, _ = scanned(tmp_path, 2)
        monkeypatch.setattr(
            "ghostbreak.kits.preferences.load_weights",
            lambda *a, **k: pytest.fail("read data/private/kit-weights.json"),
        )
        assert generate_kits(app, "house").kits

    def test_solver_defaults_are_unchanged(self) -> None:
        assert solve.BEAM_WIDTH == 8 and callable(build_kits)
        assert load_preset("DnB").k == 1.5


class TestStore:
    @pytest.fixture()
    def kit(self, tmp_path):
        app, root, _ = scanned(tmp_path, 2)
        (kit,) = generate_kits(app, "house", "tech", seed=3).kits
        return app, root, kit

    def test_reuse_works_without_the_library(self, kit) -> None:
        app, root, made = kit
        before = evaluate_stored(app, made).to_dict()
        shutil.rmtree(root)
        for name in (sources.SOURCES_FILE, sources.FEATURES_FILE, sources.CALIBRATION_FILE):
            (app / name).unlink()
        loaded = get_kit(app, made.id)
        assert loaded == made
        assert all(path.is_file() for path in loaded.sample_paths().values())
        assert loaded.damaged_roles() == []
        assert evaluate_stored(app, loaded).to_dict() == before == made.document["evaluation"]

    def test_rename(self, kit) -> None:
        app, _, made = kit
        assert rename_kit(app, made.id, "  New name ").name == "New name"
        reloaded = get_kit(app, made.id)
        assert (reloaded.name, reloaded.id) == ("New name", made.id)
        with pytest.raises(ValueError):
            rename_kit(app, made.id, "")

    def test_list_is_newest_first_and_survives_damage(self, kit) -> None:
        app, _, made = kit
        (later,) = generate_kits(app, "jungle", seed=9).kits
        assert [k.id for k in list_kits(app)[0]] == [later.id, made.id]
        (later.folder / "kit.json").write_text("{")
        (app / "kits" / "notes").mkdir()
        kits, unreadable = list_kits(app)
        assert ([k.id for k in kits], unreadable) == ([made.id], [later.id])
        delete_kit(app, later.id)
        assert list_kits(app)[1] == []
        assert (app / "kits" / "notes").is_dir()

    def test_delete_removes_only_the_kit(self, kit, tmp_path) -> None:
        app, root, made = kit
        (other,) = generate_kits(app, "dnb", seed=1).kits
        outside = tmp_path / "outside.txt"
        outside.write_text("keep")
        (made.folder / "samples" / "link").symlink_to(tmp_path)
        before = snapshot(root), snapshot(other.folder)
        delete_kit(app, made.id)
        assert not made.folder.exists()
        assert (snapshot(root), snapshot(other.folder)) == before
        assert outside.read_text() == "keep"
        assert [p.name for p in (app / "kits").iterdir()] == [other.id]
        with pytest.raises(KitNotFound):
            delete_kit(app, made.id)

    @pytest.mark.parametrize("bad", ["", ".", "..", "../kits", "/", "a" * 63, "A" * 64, None, 5])
    def test_ids_cannot_leave_the_store(self, kit, bad) -> None:
        app, _, made = kit
        for call in (get_kit, delete_kit):
            with pytest.raises(ValueError):
                call(app, bad)
        assert made.folder.is_dir()

    def test_symlinked_kit_folder_is_not_followed(self, kit, tmp_path) -> None:
        app, root, _ = kit
        (app / "kits" / ("0" * 64)).symlink_to(root)
        before = snapshot(root)
        for call in (get_kit, delete_kit):
            with pytest.raises(KitNotFound):
                call(app, "0" * 64)
        assert snapshot(root) == before

    def test_edited_documents_are_rejected(self, kit) -> None:
        app, _, made = kit
        path = made.folder / "kit.json"
        for change in ({"kit_id": "0" * 64}, {"version": 2}, {"genre": "polka"}, {"samples": {}}):
            write_json(path, {**made.document, **change})
            with pytest.raises(ValueError):
                get_kit(app, made.id)
        escaped = json.loads(json.dumps(made.document))
        escaped["samples"]["kick"]["path"] = "../../../secret.wav"
        write_json(path, escaped)
        with pytest.raises(ValueError):
            get_kit(app, made.id)

    def test_damaged_samples_are_reported(self, kit) -> None:
        _, _, made = kit
        paths = made.sample_paths()
        paths["kick"].write_bytes(b"x")
        paths["hat"].unlink()
        assert made.damaged_roles() == ["hat", "kick"]

    def test_failed_write_leaves_nothing(self, kit, monkeypatch) -> None:
        app, _, made = kit
        def boom(*args, **kwargs):
            raise OSError("disk full")
        monkeypatch.setattr(store, "write_json", boom)
        with pytest.raises(OSError):
            generate_kits(app, "jungle")
        assert [p.name for p in (app / "kits").iterdir()] == [made.id]
