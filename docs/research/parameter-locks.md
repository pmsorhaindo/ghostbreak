# Audio parameter locks on the MKII (#67, #6)

**Decision — use index 31 for isolated Flex sample locks.** Only that assignment has a hardware capture.
Keep AMP VOL at 15 as a writer assumption. Wait for Michael's single-save session before adding expressive locks.
Compare all 32 bytes to find each control, test combined locks and check whether default-valued locks survive.
For steps 1–64 the record starts at `audio track + 98 + 32 × (step − 1)`. Indices start at 0. `0xFF` means unlocked.
Ranges below describe the controls. W means writer notes, M the manual, H the #6 hardware report and F the format notes.
The table is mirrored in [lockspec.py](../../src/ghostbreak/project/lockspec.py) and served over RPC `locks.registry` ([rpc.md](../rpc.md)). A test keeps both in step, so edit them together.

| Index | Page | Parameter (FX examples by type) | Status | Source | Manual range or unit |
| ---: | --- | --- | --- | --- | --- |
| 0 | Flex SRC | PTCH | **inferred** | W, M A.2 | ±1 octave, integer steps in semitones |
| 1 | Flex SRC | STRT | **inferred** | W, M A.2, §13.2.2 | linear start, range unknown, or SL1–SL64 |
| 2 | Flex SRC | LEN | **inferred** | W, M A.2 | slices or time, range unknown |
| 3 | Flex SRC | RATE | **inferred** | W, M A.2 | negative reverses, zero stops, limits unknown |
| 4 | Flex SRC | RTRG | **inferred** | W, M A.2 | retrigs, range unknown |
| 5 | Flex SRC | RTIM | **inferred** | W, M A.2 | sequencer steps, range unknown |
| 6 | LFO | SPD1 | **inferred** | W, M §11.4.7 | tempo-synced, range unknown |
| 7 | LFO | SPD2 | **inferred** | W, M §11.4.7 | tempo-synced, range unknown |
| 8 | LFO | SPD3 | **inferred** | W, M §11.4.7 | tempo-synced, range unknown |
| 9 | LFO | DEP1 | **inferred** | W, M §11.4.8 | 127 allows full excursion, limits unknown |
| 10 | LFO | DEP2 | **inferred** | W, M §11.4.8 | 127 allows full excursion, limits unknown |
| 11 | LFO | DEP3 | **inferred** | W, M §11.4.8 | 127 allows full excursion, limits unknown |
| 12 | AMP | ATK | **inferred** | W, M §11.4.5 | time, unit unknown |
| 13 | AMP | HOLD | **inferred** | W, M §11.4.5 | steps by default, infinite available |
| 14 | AMP | REL | **inferred** | W, M §11.4.5 | time, unit unknown |
| 15 | AMP | VOL (writer-assumed) | **inferred** | W, M §11.4.5 | unknown |
| 16 | AMP | BAL | **inferred** | W, M §11.4.5 | unknown |
| 17 | AMP | N/A (XVOL is scene-only) | **unknown** | W, M §11.4.5, C.7 | unknown |
| 18 | FX1 | Filter A · BASE | **unknown** | M B.2, C.7 | unknown |
| 19 | FX1 | Filter B · WIDTH | **unknown** | M B.2, C.7 | unknown |
| 20 | FX1 | Filter C · Q | **unknown** | M B.2, C.7 | unknown |
| 21 | FX1 | Filter D · DEPTH | **unknown** | M B.2, C.7 | negative inverts, limits unknown |
| 22 | FX1 | Filter E · ATK | **unknown** | M B.2, C.7 | time, unit unknown |
| 23 | FX1 | Filter F · DEC | **unknown** | M B.2, C.7 | time, unit unknown |
| 24 | FX2 | Delay A · TIME | **unknown** | M B.12, C.7 | synced, 256th notes (table 1–128) |
| 25 | FX2 | Delay B · FB | **unknown** | M B.12, C.7 | unknown |
| 26 | FX2 | Delay C · VOL | **unknown** | M B.12, C.7 | unknown |
| 27 | FX2 | Delay D · BASE | **unknown** | M B.12, C.7 | unknown |
| 28 | FX2 | Delay E · WDTH | **unknown** | M B.12, C.7 | unknown |
| 29 | FX2 | Delay F · SEND | **unknown** | M B.12, C.7 | unknown |
| 30 | Sample | Static slot? (**unconfirmed**, stayed `0xFF` on Flex) | **unknown** | F §12, H | unknown |
| 31 | Sample | Flex sample lock | **known** | H, M §§8, 12.6 | Flex sample slots 001–128 |

## How to read the map

**Known** means observed on Michael's MKII. **Inferred** follows the writer's
page layout and the manual's control order. **Unknown** leaves the assignment open.
Target MKII OS 1.40C with the Blank01 Modwerk 0.8.5 baseline
(`OS_VERSION=R0178  MW 0.8.5`). Record the actual build with each result.

- **Page order matters.** The manual (§11.4 and C.7) lists SRC, **AMP, LFO**, FX1, FX2.
  The staged predictions use SRC, **LFO, AMP**, FX1, FX2 per W and #67.
  The manual gives no bank offsets. If the record followed MIDI control change (CC) order,
  A07–A09 would change 6–8, A12 would change 15 and A13 would change 9.
  Check those alternatives in A14 too. AMP slot six is N/A in C.7.
  W calls it XVOL, but §11.4.5 restricts XVOL to scenes. Leave 17 alone.
- **Part defaults.** At Part +291, [bank.py](../../src/ghostbreak/project/bank.py)
  records the measured empty-bank bytes in `_LFO_AMP_FX_VALUES_DEFAULT`.
  The first six look like LFO (`20 20 20 00 00 00`), then AMP (`00 7F 7F 40 40 7F`).
  This supports LFO 6–11 and AMP 12–17 in the lock record, still **inferred**.
  The inferred defaults are DEP1 and ATK at 0, HOLD and REL at `0x7F`, and
  VOL fourth in AMP at `0x40`. Check the display for endpoint defaults before
  choosing step 9, especially on A07–A09 and A12.
- **Machine.** The break writer uses Flex only. SRC 0–5 depend on the machine
  (§11.4.3, Appendix A). Static has the same six MAIN labels as Flex, with
  unknown lock encoding. Thru has input selectors and levels, Neighbor has
  no MAIN controls and Pickup's loop controls cannot be parameter locked.
- **Effect.** The six-byte groups 18–23 and 24–29 are inferred. Rows show
  examples in manual order only. All six labels depend on the effect. For
  instance, Parametric EQ starts with FRQ1, GN1, Q1 (B.3). The manual lists
  choices (§11.4.10) without specifying new-project defaults. An [Elektronauts post](https://www.elektronauts.com/t/octatrack-filter-sound/136561?page=3)
  suggests FX1 Multi Mode Filter and FX2 Echo Freeze Delay (**unconfirmed**).
  Defaults on this build remain unknown. Record both types.
- **Raw bytes.** [plocks.py](../../src/ghostbreak/project/plocks.py) reads and
  sets indices 0–29 on existing sample trigs. Its 0–127 input check and REL
  helper at 14 establish no scaling. [bank.py](../../src/ghostbreak/project/bank.py)
  assumes VOL at 15 and raw 64 = 0 dB from the empty bank's `0x40` and AMP
  layout. [Preflight](../../src/ghostbreak/project/preflight.py) expects just
  that lock at 0–64 per hit. Neither assumption has a VOL lock capture.
- **Hardware.** In #6 a Flex sample lock alone stored `slot − 1` at 31
  (002 → `01`, 003 → `02`, hex). On existing trigs the sample-trig mask at +9
  and possible lock-trig mask at +25 stayed unchanged. F §13 reports +25
  clear for ordinary p-locked sample trigs. Check +17 (trigless) and +25
  independently. Static and combined locks remain untested. [Micro-timing](microtiming-encoding.md)
  has separate two-byte records at track +2210, including TRIG COUNT.
- **Later Static capture.** F §12 reports two **unconfirmed** hypotheses.
  Compare indices 30 and 31 to distinguish a separate Static slot at 30
  (octapy) from a shared slot at 31 (Manager).

## What the capture must settle

For each row compare the changed index, raw extrema and intermediate byte
with the exact displayed values and units. Check sign, spacing and special
values. **Byte-to-unit mappings remain unknown until capture.** Three points
can disprove a proposed scale but cannot establish a full curve.

| Control | Question for the diff or later measurement | Possible writer use |
| --- | --- | --- |
| PTCH | Where is neutral, how fine are pitch increments, and does an explicit default persist? | Tune individual voiced hits from [#25](pitch-estimation.md) |
| STRT | How does position scale with sample length and SLIC off? | Shift the attack per hit |
| LEN | Does a lock survive with LEN off, and what does TIME measure from STRT? | Cut tails short |
| RATE | Where are reverse, stop and normal speed in the active RATE/TSTR mode? | Reverse or slow a hit |
| RTRG | Does the count include the initial hit? Is there an infinite setting? | Set fill density |
| RTIM | Which fractions of a step are available and how are they spaced? | Time flams and rolls |
| AMP ATK | How does the displayed rise scale with time and ATCK mode? | Soften a transient |
| AMP HOLD | How are finite steps and infinity stored with SYNC as found? | Set sustain before release |
| AMP REL | Which endpoint, if any, means infinite? How long is the fade? | Match decay using [#24](decay-envelope-measures.md) |
| Filter BASE | Which byte moves with WIDTH fixed? How does it scale with frequency? | Sweep cutoff across hits |
| Filter Q | Which byte changes independently of BASE? Which cutoff does SETUP target? | Accent resonance |
| DEP1 | Where is zero and how does depth scale for the selected target? | Vary modulation per hit |
| AMP VOL | Does 15 change? Which raw values correspond to silence and unity? | Verify velocity accents |

A09 tests storage. For #24, measure a separate REL sweep on a sustained
tone with fixed ATK and finite HOLD at two tempos before converting decay
measures to knob settings. AMP has no separate DEC. For #25, check actual
pitch intervals before translating estimates to PTCH. BAL, SPD1–3, DEP2–3,
other FX controls and alternate SETUP modes remain outside this session.

## One MKII session for Michael (#67)

Staged blank project, bank A, 120 BPM, 16-step patterns at 1X, Flex 001 kick / 002 snare / 003 hat on T1-T3, T1 sample trigs on steps 1, 5, 9, 13 in A01-A14 (pre-placed), A15 has no trigs, A16 is the untouched control.

For A01–A13, lock one parameter per pattern. Use minimum on step 1, maximum
on step 5 and halfway between default and maximum on step 9. **If the default
is either endpoint, use halfway between minimum and maximum on step 9.**
Leave step 13 unlocked except on A01. Michael notes the displayed text for
every lock. One SAVE PROJECT at the end, then USB mode.

| Pattern | One parameter locked on T1 | Page | Expected index (status) |
| --- | --- | --- | --- |
| A01 | PTCH (Flex pitch); step 13 is locked back to its default value to see whether a default-valued lock is stored | SRC | 0 (inferred) |
| A02 | STRT (sample start) | SRC | 1 (inferred) |
| A03 | LEN (length) | SRC | 2 (inferred) |
| A04 | RATE | SRC | 3 (inferred) |
| A05 | RTRG (retrig count) | SRC | 4 (inferred) |
| A06 | RTIM (retrig time) | SRC | 5 (inferred) |
| A07 | AMP ATK | AMP | 12 (inferred) |
| A08 | AMP HOLD | AMP | 13 (inferred) |
| A09 | AMP REL | AMP | 14 (inferred; writer helper exists) |
| A10 | FX1 filter cutoff (the filter's frequency parameter; record the FX1 type shown) | FX1 | within 18-23 (unknown which) |
| A11 | FX1 filter resonance (Q) | FX1 | within 18-23 (unknown which) |
| A12 | LFO depth, DEP1 | LFO | 9 (inferred) |
| A13 | AMP VOL | AMP | 15 (writer-assumed) |
| A14 | Step 1 sample lock 002 + PTCH max, step 5 sample lock 003 + VOL min, step 9 sample lock 002 + clearly non-default REL from A09 step 9 (log exact value), step 13 unlocked | SRC+AMP | 0/14/15 plus 31 |
| A15 | OPTIONAL dim green lock trig with one parameter lock on an empty step | any | masks +17/+25 |
| A16 | untouched control | none | none |

### Run sheet

1. The staged project cannot preselect the FX1 type, because its Part byte
   is not decoded. Michael records both FX types at load. Keep the original
   private under `<card-folder>`. Michael loads a spare-card copy and logs
   the OS, T1 defaults, SRC and AMP SETUP and LFO1 target. Leave the Part unchanged. SETUP controls cannot be locked.
2. Select T1 in GRID RECORDING. To lock a value, hold its [TRIG] and
   turn the relevant DATA ENTRY knob. Verify the inverted display (§12.5).
   Log pattern, step, label and exact text, including signs and special values.
   If the default equals MIN or MAX, set **step 9 halfway between MIN and MAX**.
   At a default-valued endpoint, turn away and back and log whether the lock
   indication persists. Flag any unavailable lock.
3. Apply the table to A01–A09. On A01 step 13 turn PTCH away and back to
   default while holding [TRIG]. Check whether the display still shows a lock.
   Leave step 13 alone elsewhere.
4. For A10 use **BASE** with WIDTH unchanged. For A11 use **Q** on MAIN.
   If FX1 is not the Multi Mode Filter at load, log the mismatch and
   skip A10–A11 to preserve the shared Part, or switch FX1 to it before
   starting and log that as the one Part edit.
   Complete A12 and A13 as listed.
5. On A14 hold [TRIG], select the slot with LEVEL and confirm with [YES]
   (§12.6). Add the indicated parameter lock on that same trig. Check both.
6. On optional A15, place a dim green **lock trig** with [FUNC] + [TRIG]
   on an empty step and lock one parameter. Log the step, colour and trig
   type actually shown, even if it is a bright green **trigless trig**
   (§§12.4.3–4).
7. Leave A16 untouched. Perform **one SAVE PROJECT**, enter USB mode and
   copy the save back separately under `<card-folder>`.
8. [Diff](../roundtrip-diff.md) staged and saved `bank01.work`. Check the
   checksum, A16 and unlocked steps for unrelated changes. For T1 in A01–A16,
   `track = 22 + 36588 × (pattern number − 1) + 8`. Record every changed
   index and hex pair, plus all eight bytes of each mask (+9, +17, +25).
   Treat diff labels as predictions. Compare A14 steps 1/5/9 with A01 step 5,
   A13 step 1 and A09 step 9 respectively, checking 30 and 31 separately.
   A15 alone cannot establish both green trig types' mask rules.

## Sources and provenance

- **M** — Elektron [Octatrack MKII User Manual, OS 1.40C](https://www.elektron.se/wp-content/uploads/2026/08/Octatrack-MKII-User-Manual_ENG_OS1.40C_260827.pdf),
  §8 (slot counts, p. 28), §§11.4, 12.4–12.6 (pp. 57–62, 66–68),
  §13.2.2 (slice labels, p. 82), Appendix A (pp. 117–121),
  B.2–3, B.12 (pp. 123–124, 133) and C.7 (pp. 139–140).
- **W** — [Project writer](../project-writer.md), including open assumptions,
  [bank writer](../bank-writer.md) and [AMP REL notes](parts-vs-sample-locks.md).
- **F** — [Format notes](octatrack_file_format.md) §§5, 10–13 for offsets,
  sentinel and mask observations. The Flex finding below updates §12.
- **H** — Michael's [#6 capture](https://github.com/pmsorhaindo/ghostbreak/issues/6#issuecomment-7680485763)
  and #67 brief, reported MKII 1.40C / Modwerk 0.8.5 results. No private files inspected.
- Elektronauts, **unconfirmed** — [FX defaults, post 56](https://www.elektronauts.com/t/octatrack-filter-sound/136561?page=3)
  and [retrig observations, posts 4–6](https://www.elektronauts.com/t/clarifying-sample-re-trig-functionality/3235).
  Leading silence or the next trig may obscure repeats. Neither thread establishes bytes.

Provenance: did not read ot-tools or ot-tools-io source.
