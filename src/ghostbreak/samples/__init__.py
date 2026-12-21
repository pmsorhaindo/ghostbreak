"""Import samples into an Octatrack set's AUDIO pool.

Sources are read and hashed, then left alone. Copies are 44.1 kHz, 16- or
24-bit, mono or stereo. See ``docs/sample-import.md``.
"""

from ghostbreak.samples.pool import ImportResult, ImportedSample, import_samples
from ghostbreak.samples.process import (
    LeadingSilence,
    MonoFold,
    ProcessingRecord,
    TailTrim,
    display_key,
    fold_mono,
    report_leading_silence,
    short_names,
    trim_tail,
)
from ghostbreak.samples.recipe import Recipe, RecipeError

__all__ = [
    "ImportResult",
    "ImportedSample",
    "LeadingSilence",
    "MonoFold",
    "ProcessingRecord",
    "Recipe",
    "RecipeError",
    "TailTrim",
    "display_key",
    "fold_mono",
    "import_samples",
    "report_leading_silence",
    "short_names",
    "trim_tail",
]
