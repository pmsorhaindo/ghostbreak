"""Ghostbreak: drum breaks as Elektron Octatrack projects.

The sample importer is the first piece. The project and bank writer will
live beside it and consume :class:`ghostbreak.samples.ImportedSample`.
"""

from ghostbreak.samples import ImportResult, ImportedSample, import_samples

__version__ = "0.0.1"

__all__ = [
    "ImportResult",
    "ImportedSample",
    "import_samples",
    "__version__",
]
