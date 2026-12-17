"""Kit manifests, folklore style presets, the #64 adapter and kit search."""

from ghostbreak.kits.adapter import VariantInputs, kit_to_variant_inputs
from ghostbreak.kits.manifest import (
    CORE_ROLES,
    KITS_ROOT,
    VARIANT_ROLES,
    Kit,
    KitEntry,
    KitFlags,
    kit_id,
    load_kit,
    save_kit,
)
from ghostbreak.kits.presets import STYLES, StylePreset, load_preset, load_presets
from ghostbreak.kits.solve import (
    BuildKitsResult,
    BuiltKit,
    KitScores,
    build_kits,
)

__all__ = [
    "CORE_ROLES",
    "KITS_ROOT",
    "STYLES",
    "VARIANT_ROLES",
    "BuildKitsResult",
    "BuiltKit",
    "Kit",
    "KitEntry",
    "KitFlags",
    "KitScores",
    "StylePreset",
    "VariantInputs",
    "build_kits",
    "kit_id",
    "kit_to_variant_inputs",
    "load_kit",
    "load_preset",
    "load_presets",
    "save_kit",
]
