# Private one-shot index

From the repository root, point the command at a folder of one-shots.

```sh
ghostbreak-index "<pool>"
```

The same command works as `python -m ghostbreak.samples.index "<pool>"`.
It scans subfolders for `.wav`, `.wave`, `.aif`, `.aiff` and `.aifc` files
regardless of case. It skips symbolic links within the pool and macOS
`._` sidecars. Choose a pool of one-shots because the scan includes any
loops in that folder too. It only reads sources. It never converts audio
or writes a project.

The command writes `data/private/sample-index.json` and reads
`data/private/sample-labels.json` if present. Both paths are relative to
the working directory. Git ignores `data/private/` at the repository root.
Keep the index, overrides and terminal report private. For separate pools,
use separate files in the ignored directory.

```sh
ghostbreak-index "<pool>" --output data/private/kit-index.json --overrides data/private/kit-labels.json
```

## How labels are chosen

An exact override wins. Otherwise the scan checks the nearest enclosing
folder first and works up to the pool folder, inclusive. If no folder
gives a single class, it checks the filename without its extension.
A name with cues for multiple classes is ambiguous and the scan moves on.

Words are matched case-insensitively. Digits, spaces, punctuation and
underscores separate words, so `BD01` matches `bd` and `chatter` does
not match `hat`.

| Class | Cues |
| --- | --- |
| `kick` | kick, kicks, bd, bass drum, bass drums, bassdrum, bassdrums |
| `snare` | snare, snares, sd |
| `hat` | hat, hats, hihat, hihats, hh, ch, oh, chh, ohh (hi-hat matches via hat) |
| `perc` | perc, percs, percussion, clap, rim, rimshot, shaker, tom and their plurals |
| `other` | No clear match, or an explicit override |

The report counts every class, including zero counts. It lists unresolved
paths as `unclassified`. They count toward `other`. An explicit `other`
override marks a file as reviewed and removes it from that list.

## Correcting labels

Copy the exact `path` from the index into the overrides JSON object. Use
forward slashes and preserve case. This example uses synthetic names.

```json
{
  "Kit A/Hit_01.wav": "snare",
  "Kit B/Hit_01.wav": "other"
}
```

Rerun the command to apply the corrections. The overrides file is read-only
to the indexer. A missing explicit `--overrides` file, malformed JSON,
unknown class, unmatched path or unreadable audio stops the build and
leaves the previous index in place. The output must be a separate
`.json` file outside the pool. The command replaces it on success.

## Index fields

The index is a JSON array sorted by pool-relative `path`. Each row includes
`class`, `class_source` (`folder`, `filename`, `override` or `unclassified`),
`sample_rate` in Hz, `bit_depth`, `channels`, `frames` and `sha256` of the
entire source file. Length in seconds is `frames / sample_rate`. A stereo
frame counts once. Identical files at different paths keep separate rows
and can have different labels.

The [library survey](research/sample-library-survey.md) explains why
folder and filename cues come first. The index uses no acoustic classifier.

Kit-facing descriptors, the one-shot gate and closed/open-hat (and perc)
sub-roles live in a separate private cache. See
[`sample-features.md`](sample-features.md). Do not put sub-roles in
`sample-labels.json`.
