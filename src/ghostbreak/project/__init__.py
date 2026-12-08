"""Octatrack project and bank writer.

:func:`write_break` imports three one-shots and writes the 26 ``.work``
files of a milestone-1 set. ``PATH=`` values come from
:attr:`ghostbreak.samples.ImportedSample.project_path`.
"""

from ghostbreak.project.card import CardWriteError, WrittenSet, write_break

__all__ = [
    "CardWriteError",
    "WrittenSet",
    "write_break",
]
