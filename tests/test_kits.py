"""Synthetic tests for kit manifests, folklore presets and the #64 adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ghostbreak.generator import generate_bank
from ghostbreak.generator.variants import plan_variants
from ghostbreak.kits import (
    Kit,
    KitEntry,
    KitFlags,
    STYLES,
    kit_id,
    kit_to_variant_inputs,
    load_kit,
    load_preset,
    load_presets,
    save_kit,
)
from ghostbreak.kits.manifest import KITS_ROOT
from ghostbreak.samples.features import CACHE_VERSION, CALIBRATION_VERSION
from ghostbreak.samples.selection import _representative, select_samples


def _entry(digest: str, path: str, **flags: object) -> KitEntry:
    return KitEntry(sha256=digest, relative_path=path, flags=KitFlags(**flags))


def _kit(
    *,
    seed: int = 39,
    style: str = "jungle",
    core: dict[str, KitEntry] | None = None,
    variants: dict[str, KitEntry] | None = None,
) -> Kit:
    return Kit(
        style=style,
        seed=seed,
        core=core
        or {
            "kick": _entry("1" * 64, "kick/a.wav"),
            "snare": _entry("2" * 64, "snare/a.wav"),
            "hat": _entry("3" * 64, "hat/a.wav"),
            "perc": _entry("4" * 64, "perc/a.wav"),
        },
        variants=variants or {},
        config_hash="config",
        index_hash="index",
        cache_version=CACHE_VERSION,
        calibration_version=CALIBRATION_VERSION,
    )


def test_kit_round_trip_bytes_and_stable_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    kit = _kit(
        variants={
            "ghost_snare": _entry("5" * 64, "snare/b.wav", trim=True),
            "alt_hat": _entry("6" * 64, "hat/b.wav", fold=False, short_name="Hat_B____"),
        }
    )
    first_id = kit_id(kit)
    assert first_id == kit_id(Kit.from_json(json.loads(kit.canonical_bytes())))
    assert len(first_id) == 64

    path = save_kit(kit, "demo")
    assert path == KITS_ROOT / "demo.json"
    assert path.resolve().is_relative_to((tmp_path / "data/private/kits").resolve())
    on_disk = path.read_bytes()
    reloaded = load_kit("demo")
    assert kit_id(reloaded) == first_id
    assert save_kit(reloaded, "demo").read_bytes() == on_disk
    assert reloaded == kit


def test_changed_seed_changes_kit_id() -> None:
    assert kit_id(_kit(seed=1)) != kit_id(_kit(seed=2))


@pytest.mark.parametrize(
    "build",
    [
        lambda: _kit(core={"kick": _entry("1" * 64, "kick/a.wav"), "cowbell": _entry("9" * 64, "x.wav"), "snare": _entry("2" * 64, "snare/a.wav"), "hat": _entry("3" * 64, "hat/a.wav")}),
        lambda: KitEntry("1" * 64, "/abs/kick.wav"),
        lambda: KitEntry("1" * 64, "../escape/kick.wav"),
        lambda: _kit(variants={"kick": _entry("1" * 64, "kick/b.wav")}),
    ],
)
def test_unknown_role_and_bad_paths_rejected(build) -> None:
    with pytest.raises(ValueError):
        build()


def test_load_save_reject_absolute_dotdot_and_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    kit = _kit()
    kits = tmp_path / "data" / "private" / "kits"
    kits.mkdir(parents=True)

    with pytest.raises(ValueError, match="absolute"):
        save_kit(kit, str(tmp_path / "outside.json"))
    with pytest.raises(ValueError, match=r"\.\."):
        save_kit(kit, "../outside")
    with pytest.raises(ValueError, match=r"\.\."):
        load_kit(Path("..", "kits", "demo").as_posix())

    # Symlink that resolves outside the kits root.
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (kits / "link.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        load_kit("link")

    with pytest.raises(ValueError, match="absolute"):
        load_kit(str(kits / "demo.json"))


def test_all_presets_load_with_folklore_source() -> None:
    presets = load_presets()
    assert tuple(presets) == STYLES
    for style in STYLES:
        preset = load_preset(style)
        assert preset.style == style
        assert preset.k > 0
        assert preset.ghost_snare_policy == "same_snare_low_vol"
        assert preset.weights
        assert preset.targets
        for role, fields in preset.targets.items():
            assert role in {"kick", "snare", "hat", "perc"}
            for field, spec in fields.items():
                assert 0.0 <= spec["lo"] <= spec["hi"] <= 100.0
                assert spec["source"] == "folklore"
                assert isinstance(field, str) and field


def _rows_two_per_class() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label in ("kick", "snare", "hat", "perc"):
        for index, tag in enumerate("ab"):
            rows.append(
                {
                    "class": label,
                    "path": f"{label}/{tag}.wav",
                    "sha256": f"{label}-{tag}".ljust(64, "0"),
                }
            )
    return rows


def _kit_from_selection(rows: list[dict[str, object]], *, seed: int, style: str) -> Kit:
    breaks = generate_bank(seed, count=2, styles=[style])
    kits = select_samples([_representative(breaks)] * 2, rows, seed=seed)
    by_path = {str(row["path"]): str(row["sha256"]) for row in rows}
    core_roles = ("kick", "snare", "hat", "perc")
    core = {
        role: KitEntry(by_path[kits[0][track].as_posix()], kits[0][track].as_posix())
        for track, role in enumerate(core_roles)
        if track < len(kits[0])
    }
    variants: dict[str, KitEntry] = {}
    # Capture every second-kit path so adapter rows stay equivalent to the
    # synthetic index that plan_variants saw (including unused alt kicks).
    role_for_track = {0: "alt_kick", 1: "ghost_snare", 2: "alt_hat", 3: "second_perc"}
    for track, role in role_for_track.items():
        if track >= len(kits[0]) or track >= len(kits[1]):
            continue
        if kits[1][track] == kits[0][track]:
            continue
        path = kits[1][track].as_posix()
        variants[role] = KitEntry(by_path[path], path)
    return Kit(
        style=style,
        seed=seed,
        core=core,
        variants=variants,
        config_hash="config",
        index_hash="index",
        cache_version=CACHE_VERSION,
        calibration_version=CALIBRATION_VERSION,
    )


def test_adapter_matches_plan_variants_on_synthetic_rows() -> None:
    seed = 103
    style = "jungle"
    rows = _rows_two_per_class()
    breaks = generate_bank(seed, count=4, styles=[style])
    direct = plan_variants(breaks, rows, seed=seed)

    kit = _kit_from_selection(rows, seed=seed, style=style)
    inputs = kit_to_variant_inputs(kit)

    assert inputs.defaults == tuple(
        direct.sources[slot - 1] for slot in direct.defaults
    )
    assert set(inputs.variant_sources) <= {
        "alt_kick",
        "ghost_snare",
        "alt_hat",
        "second_perc",
    }
    assert {(row["class"], row["path"]) for row in inputs.rows} == {
        (row["class"], row["path"]) for row in rows
    }

    adapted = plan_variants(breaks, inputs.rows, seed=seed)
    assert adapted == direct
