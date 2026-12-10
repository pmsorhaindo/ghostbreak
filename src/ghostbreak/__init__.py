"""Ghostbreak: drum breaks as Elektron Octatrack projects.

The sample importer copies one-shots into a set's audio pool. The project
writer consumes :class:`ghostbreak.samples.ImportedSample` and writes the
milestone-1 ``.work`` files.
"""

from ghostbreak.project import CardWriteError, WrittenSet, write_break
from ghostbreak.samples import ImportResult, ImportedSample, import_samples

__version__ = "0.0.1"

__all__ = [
    "CardWriteError",
    "ImportResult",
    "ImportedSample",
    "WrittenSet",
    "import_samples",
    "write_break",
    "__version__",
]
