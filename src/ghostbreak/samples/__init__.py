"""Import samples into an Octatrack set's AUDIO pool.

Sources are read and hashed, then left alone. Copies are 44.1 kHz, 16- or
24-bit, mono or stereo. See ``docs/sample-import.md``.
"""

from ghostbreak.samples.pool import ImportResult, ImportedSample, import_samples

__all__ = [
    "ImportResult",
    "ImportedSample",
    "import_samples",
]
