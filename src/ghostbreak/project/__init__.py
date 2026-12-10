"""Octatrack project and bank writer.

Not implemented. Issues #2–#6 will write ``project.work`` and the bank
files. They should take :attr:`ghostbreak.samples.ImportedSample.project_path`
and emit it as a ``PATH=`` value: forward slashes, relative to the project
folder (``../AUDIO/...`` when the copy lives in the set's audio pool).
:attr:`~ghostbreak.samples.ImportedSample.source_sha256` is the same for
repeated inputs; the writer decides whether those share one slot. This
package does not drop the extra copy.
"""
