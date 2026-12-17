"""Kit manifests, folklore style presets and the #64 variant adapter."""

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

__all__ = [
    "CORE_ROLES",
    "KITS_ROOT",
    "STYLES",
    "VARIANT_ROLES",
    "Kit",
    "KitEntry",
    "KitFlags",
    "StylePreset",
    "VariantInputs",
    "kit_id",
    "kit_to_variant_inputs",
    "load_kit",
    "load_preset",
    "load_presets",
    "save_kit",
]
