# Slice chains versus one slot per hit (#23, F3-A of #106)

**Decision for v0.1: keep one Flex slot per hit.** Slice chains are an
opt-in layout for later (`layout="chain"`, planned in F3-C of #106). The
software that can be built before any hardware capture is the chain WAV and
its manifest, in [`ghostbreak.samples.chain`](../../src/ghostbreak/samples/chain.py).
Nothing in this note or in that module writes `markers.work`, `.ot` or a
bank. The slice marker encoding is **unknown** until the captures in
[the capture plan](#hardware-capture-plan-a17a19-110) are done.

Sources: MKII manual OS 1.40C §§4.4, 8, 8.1, 12.6 and 13.2.1 (trim and slice,
slice grid), the rendered docs.rs pages for `ot_tools_io::slices::Slice`,
`projects::SlotAttributes` and `markers::MarkersFile`, and the repository's
own notes ([format notes](octatrack_file_format.md) §7,
[parts versus sample locks](parts-vs-sample-locks.md)). No ot-tools source
was read (#17). Figures marked *unknown* or *unverified* have not been
confirmed on 1.40C.

## The two designs

**Slot per hit (today).** Every distinct hit is its own 44.1 kHz WAV and its
own Flex slot. A pattern picks a hit through the Part's track default, or per
trig through a sample lock. This is what
[`assign_slots`](../slot-assignment.md) and the
[kit-banks writer](../bank-writer.md) do.

**Slice chain.** A break's hits are concatenated into one WAV of up to 64
slices. A track loads the chain into one slot, turns SLIC on, and each trig
picks a slice with STRT (parameter-lockable per trig). Slice positions are
stored in the slot's record in `markers.work` as sample frame counts. The
manual's CREATE SLICE GRID offers 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 or 64
equal slices. Equal grids do not fit hits of different lengths, so a chain
needs a hand-written slice array. That array is the part nobody has seen
on disk yet.

## Comparison

| Question | Slot per hit | Slice chain |
| --- | --- | --- |
| Slots used | One per distinct hit. | One per chain (one chain can feed all four tracks), at most 64 hits each. |
| Flex RAM | Sum of the hits. | Sum of the hits plus any guard silence. The same audio, one allocation. Flex samples live in RAM either way (default 64 of 85.5 MB, manual §8.1). |
| Static (streamed) | Works the same as Flex for plain playback. | Slice playback from Static is *unknown*. Plan Flex only. |
| Padding for microtiming (#13) | A padded copy is one more file and slot. | Each padded variant is one more slice. Delay amounts multiply the slice count against the 64 limit. |
| Per-hit decay | AMP release (REL) works on any slot, or bake the decay into a copy. | The same REL lock works. Baking a decay costs a slice per variant. |
| A different break per pattern | Part defaults or [sample locks](parts-vs-sample-locks.md) (byte location *unknown*, #8). | STRT locks per trig. A pattern's hits are a set of slice indexes. The STRT lock encoding is *unknown*. |
| Reordering or replacing | Replacing one slot changes every reference to it. | Replacing or reordering the chain changes every pattern that locks a slice index. |
| What must be written | `PATH`, `trim_end` and the checksum (confirmed on the MKII, [format notes](octatrack_file_format.md) §7). | The same, plus the slice array (*unknown*), plus STRT locks in the bank (*unknown*), plus SLIC on the track or lock. |
| Failure modes | Running out of slots. A sample lock that misses falls back to the Part's sample. | A wrong slice offset plays the neighbouring hit or a click. A sample-count mismatch shifts every later slice. A chain over 64 hits does not fit. |

### The `.ot` file is not on the critical path

The device applies trim, loop and slice data from `markers.work`, not from
`.ot` sidecars ([format notes](octatrack_file_format.md) §7). A `.ot` file is
written when the audio editor saves sample attributes and is read when a
sample is loaded into a slot. A chain build therefore needs the
`markers.work` slice layout, and no `.ot` writer. The chain manifest records
the offsets in a neutral form, so whichever file format is confirmed can be
generated from it later.

## Worked Flex slot budget

All numbers are planning arithmetic, not measurements. A Flex slot is
counted once per distinct sample (128 per project).

Assumptions: hits average 0.5 s (22,050 frames at 44.1 kHz), stereo,
and Flex RAM is 64 MiB (67,108,864 bytes) minus the 10% margin that
[`estimate_flex_ram`](../../src/ghostbreak/project/kitbanks.py) applies,
which leaves 60,397,977 bytes. Whether 24-bit Flex samples stay 24-bit in
RAM is *unknown*, so both depths are shown.

**Slots per kit bank.** `Kit` allows 4 core roles (kick, snare, hat, optional
perc) and 6 variant roles ([kits](../kits.md)), so a bank needs 3 to 10 distinct
hits. Banks take disjoint slot ranges.

| Layout | Slots per bank | Banks that fit in 128 | Total slots at 16 banks |
| --- | --- | --- | --- |
| Slot per hit, 4 core hits | 4 | 16 (the 16-kit cap) | 64 |
| Slot per hit, 4 core + 4 variants | 8 | 16 | 128 (full) |
| Slot per hit, 4 core + 6 variants | 10 | 12 (120 slots). A 13th bank needs 130. | 160 (does not fit) |
| Chain, one chain per bank | 1 | 16 (the 16-kit cap) | 16 |
| Chain, one chain per instrument class | 4 | 16 | 64 |

**Hits per break in the v0.1 pattern plan.** One kit has 4 tracks and
16 patterns, so the largest plan with a different hit per track per pattern
is 4 × 16 = 64 distinct slots, leaving 64 free ([slot
assignment](../slot-assignment.md)). One chain holds the same 64 hits in one
slot. Only the 64-slice limit applies, and padding variants (above) eat into
it.

**RAM.** Chaining the same hits does not change RAM; only the guard
silence adds to it.

| Hit size | Bytes per hit | Hits that fit in 60,397,977 bytes | RAM at 128 slots |
| --- | --- | --- | --- |
| 0.5 s, stereo, 16-bit | 88,200 | 684 | 11.3 MB for 128 hits |
| 0.5 s, stereo, 24-bit | 132,300 | 456 | 16.9 MB for 128 hits |

For 0.5 s hits the 128-slot limit binds long before RAM does. RAM becomes the
limit at 128 slots only when the average hit exceeds about 2.67 s (stereo,
16-bit) or 1.78 s (stereo, 24-bit).

A full 64-hit chain of 0.5 s stereo hits is 32 s, about 5.6 MB at 16-bit. With
`guard_frames=256` between hits it adds 63 × 256 = 16,128 frames (366 ms, 64,512 bytes at 16-bit stereo). The
longest sample a Flex slot accepts is *unknown* here. Check it in A17.

**If more are needed.**

1. Slot per hit: reuse a slot for a repeated path (already done), then share
   hits between banks inside one project, then drop to 4 core hits per
   bank. A 129th distinct path raises `ValueError` before import. There is
   no spill into Static.
2. Chain: split into a second chain when a break needs more than 64 slices.
   `build_chain` rejects a 65th hit. Padding variants should be generated
   from the slice list, never as extra WAV files.
3. Either layout: use a second project (one project per break set) when both
   limits are hit.

## What the chain builder provides (F3-B)

`build_chain(hits, sample_rate=44100, bits=16, guard_frames=0,
zero_cross_window=0)` returns the WAV bytes and a `ChainManifest`.

- Hits are integer PCM, mono or stereo, one channel count per chain, 16 or
  24-bit.
- `guard_frames` puts exactly that many silent frames between consecutive
  hits (none after the last), so a slice that is read a little long does
  not pick up the neighbour.
- `zero_cross_window=N` moves a hit's start and end to the nearest zero
  crossing inside N frames, so slice edges avoid a click. The trims are
  recorded per slice. An edge with no crossing in range is left alone.
- The manifest records, for each slice, `start`, an exclusive `end` and an
  absolute `loop` frame (or `None`), the source hit's id, path, SHA-256,
  role, frame counts and trims, and a digest of the exact PCM written. It
  records the WAV's SHA-256 and size. Up to 64 slices.
- Canonical JSON (sorted keys, compact separators, ASCII) gives a stable
  `manifest_id`. The same inputs always give the same bytes.

Offsets are frames from the start of the file (a stereo frame counts once),
the unit `markers.work` uses for `trim_start` and `trim_end`. The manifest's
slice `end` is exclusive. Whether the device's slice ends are exclusive or
inclusive is **unverified** until A17. A disabled
slice loop point is `0xFFFFFFFF` in `markers.work`, so the manifest's `None`
maps to that value. Whether the slice array uses start/end pairs, starts
only, or something else is exactly what A17 will show.

## Hardware capture plan (A17–A19, #110)

Run on Michael's MKII (OS 1.40C), inside the spare test card folder only.
These extend #67 A01–A16 in the same SAVE-diff session ([#110](https://github.com/pmsorhaindo/ghostbreak/issues/110)),
following the #16 protocol. Source samples are never modified. Record the
diffs in the research docs without copying Elektron or third-party material
(#17).

Start from a chain built by `build_chain` (for example 16 hits with
`guard_frames=0`) and a copy of the project saved before each step.

| Scenario | Action | Diff to take | Settles |
| --- | --- | --- | --- |
| A17 | CREATE SLICE GRID 16 on the chain's Flex slot, SAVE. | `markers.work` before and after. | Where the slice array sits in the 784-byte slot record, the entry width, whether positions are start/end or start only, the count field, and how a grid fills 64 entries. Also the Flex sample length limit. |
| A18 | Delete slices down to 8, SAVE. | `markers.work` saved after A17 against the one saved after A18. | Whether unused entries are zeroed, whether the count changes, and whether the array is compacted. |
| A19 | Turn SLIC on, lock STRT to slices 1, 2 and 16 on three trigs, also set LEN with SLIC, SAVE. | Bank file and `markers.work` before and after. | The STRT p-lock byte and value mapping, the SLIC flag, LEN's behaviour with slices. Also confirm that slice playback uses the written positions and not the grid. |

The same session also covers TRIG COUNT and a conditional trig. Those are
not needed for chains.

**Acceptance for building the writer.** Only after A17–A19 are recorded
should a `markers.work` slice writer, a STRT lock writer or `.ot` support be
considered. A passing playback test on the unit must follow, with the chain
slice order compared against `ChainManifest`. Until then the planner (F3-C,
[`kitlayout`](../kit-layout.md)) only reports budgets.

## Recommendation

- **Milestone 1:** neither design needs locks. One track per instrument with
  the Part default sample.
- **v0.1 "bank of breaks":** one slot per hit. The slot budget above shows it
  fits at 4 or 8 slots per kit bank, with the 16-kit cap, and it needs no
  unknown encoding.
- **Chains:** build and test the WAV and manifest now (this PR). Plan
  `layout="chain"` as budget-only output (F3-C). Enable writing only after
  A17–A19.
