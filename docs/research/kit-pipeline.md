# Kit pipeline: cohesive one-shot kits and kit swapping on the Octatrack

Research note for `docs/research/kit-pipeline.md`, 13 Dec 2026. Synthesised from two independent research passes (Claude and Gemini), their cross-critiques and a final review. Where a contested claim came from one reviewer, this note says so.

Target: Octatrack MKII, OS 1.40C (Modwerk 0.8.5 baseline). Manual cites are to the official OS 1.40C PDF ([elektron.se](https://www.elektron.se/wp-content/uploads/2026/08/Octatrack-MKII-User-Manual_ENG_OS1.40C_260827.pdf)), checked against its text on 13 Dec 2026.

Status tags:
- **VERIFIED**: source seen
- **INFERRED**: reasoned from sources or arithmetic
- **FOLKLORE**: producer convention, not measured
- **UNKNOWN**: not established for 1.40C; a way to settle it is given

Samples, generated audio, projects, indexes, ratings and learned weights stay private. They never go in this repository. Card paths are written as `<card-folder>`.

---

## TL;DR

**Recommended swap: one kit per bank.** Write the same generated breaks into several banks. Each bank's four working Parts and four saved Parts hold one kit as Flex defaults. On the MKII, switching from A05 to B05 plays the same break with another kit.
- It needs only bytes already captured on hardware: the Part Flex slot byte (#6 capture 2), and pattern Part bytes left at Part 1 (`0x8EE7` = 0, the only captured value).
- The fresh-project writer already writes all eight Part copies.
- **VERIFIED caveat (manual §8.6.3):** with the default CHAIN AFTER = PAT.LEN, a selected pattern starts only when the playing one ends. On #66's 16-bar patterns, a kit swap can take up to 16 bars.

**A lock-free kit is 4 slots.** The generator writes four tracks: kick, snare, hat and perc. A lock-free kit is therefore those four Part defaults, with ghost notes played by the same snare at low amp VOL.
- 16 kits × 4 = 64 of 128 Flex slots.
- Extra roles go through #64's sample-lock code, remapped to a separate slot range per bank, once its hardware check passes. These are a separate ghost-snare sample, an open or alternate hat, and a second perc.
- Part per kit is an opt-in for lock-free banks only. A lock stores an absolute slot, so locked hits would stay on the old kit after a Part change (INFERRED, not captured).

**Offline re-skin: a sibling project in the same set.** This is for kits bigger than RAM or more numerous than banks, and for hand-edited projects. Bank files stay byte-identical, the audio pool is shared, and the performer reaches it with CHANGE PROJECT.

**Building kits:**
1. The #34 index labels files.
2. A private descriptor cache adds numpy/scipy timbre, loudness and stereo measures, a one-shot gate and sub-roles.
3. A seeded conditional beam search picks the kick, then the other roles conditioned on it, scoring:
   - style fit
   - a shared production signature (bandwidth ceiling, noise floor, tail, crest, stereo width)
   - within-role brightness agreement
   - a pack bonus weighted by pack completeness
   - minus band masking
4. Farthest-point selection spreads the kits for diversity.

**Listening:**
- Render breaks offline with candidate kits, honouring #65 micro-timing, #66 scale and one voice per track.
- Level-match the pair to −14 LUFS, with equal attenuation of both if either exceeds −1 dBTP.
- Present them blind and log votes privately.
- Later, fit Bradley–Terry weights, kept private (Splice AI clause, #36).

**Dependencies stay numpy and scipy.** librosa, timbral_models, laion-clap, panns-inference and openl3 all pull in librosa, and current librosa requires python-soxr (LGPL), which the project excludes.

**First issue:** #75, with #76 in parallel.

---

## 1. Timbre and loudness descriptors for cohesion

### What "belongs together" means

**No published result shows that small raw descriptor distances predict that drums belong in one kit** (INFERRED by both reviewers). A kit is made of contrasting roles: a low kick, a mid snare, a bright hat. Cohesion is about:

- **A shared production signature.** Measures that show the processing chain rather than the instrument:
  - bandwidth ceiling (a 12-bit or low-passed sound versus a full-band one)
  - noise floor
  - tail or room
  - saturation, as early crest factor
  - stereo width
- **Consistent position within each role.** For example, every hit is in the bright third of its role. Compare *within-role percentiles*, never a kick's centroid with a hat's.
- **Complementary bands.** No masking between kick and perc, or between snare and clap.

Perceptual research supports the choice of axes, not the cohesion claim. Spectral centroid and log attack time are the dominant timbre dimensions in multidimensional-scaling studies:
- Grey 1977, JASA 61:1270
- McAdams et al. 1995, [doi:10.1007/BF00419633](https://doi.org/10.1007/BF00419633)
- Peeters et al. 2011, Timbre Toolbox, [doi:10.1121/1.3642604](https://doi.org/10.1121/1.3642604)

Mehrabi et al. 2018 ([arXiv:1802.05178](https://arxiv.org/abs/1802.05178)) evaluated drum-sample similarity measures against perceptual ratings, for retrieval rather than kits.

**Same pack is the strongest cheap prior** (INFERRED). A pack's author runs its hits through one processing chain, and the #34 index already stores relative paths. Weight the prior by pack completeness, because many local packs are partial downloads (`sample-library-survey.md`).

### Descriptors

All are numpy/scipy, run on an onset-aligned decoded copy, and cost milliseconds per hit. Gemini proposed a budget of under 10 ms per 1 s hit.

| Descriptor | Compute | One-shot failure modes | Cohesion use |
| --- | --- | --- | --- |
| Spectral centroid | Energy-weighted mean over STFT frames within −40 dB of the peak frame (Peeters 2011) | Click-dominated kicks; quiet tails drag it down | Within-role percentile agreement |
| Rolloff 85/95%, **bandwidth ceiling** | Cumulative-energy frequency. Ceiling = highest band within 60 dB of the spectral peak | Low-rate or lossy sources cap it; those are real signatures | **Signature** (lo-fi vs full-band) |
| **Four-band ratios** (sub 20–90 Hz, body 90–300 Hz, mid 0.3–3 kHz, air 3–16 kHz) | Log-energy ratios (Gemini) | DC offset inflates sub | **Masking** term; warmth or brightness tilt |
| Spectral flatness, attack (0–15 ms) and body (15–100 ms) | Geometric over arithmetic mean of power (Gemini's split) | Silent bins; bit-crushing inflates it | Role sanity (tonal vs noisy); signature |
| Attack | Raw unsmoothed 10→90% rise (Gemini), plus the existing LAT | LAT's 5 Hz smoothing read a 10 ms ramp as 70.7 ms (`decay-envelope-measures.md`) | Role-relative only |
| **Early crest** | Peak 0–30 ms over RMS 0–80 ms, dB | Clipping | **Signature** (crushed vs dynamic) |
| Decay, floor, tail | Existing `measure_envelope` (T20/T30, −20/−40 dB, floor, tail-to-floor, `valid`) | Reverb vs sustain; loops | **Signature** (dry vs roomy) and the **per-pattern decay gate** (§3) |
| Hit loudness | K-weighted mean-square, max over a sliding 50 ms window, no gating. Ghostbreak's own measure | Not comparable to LUFS standards | Level matching and outlier penalty only |
| Sample peak and true peak | max\|x\|, and 4× `resample_poly` oversampling | Intersample overs | Reject clipped sources |
| Pitch | Existing `estimate_pitch`; abstains on hats | Layered kicks ambiguous (55 vs 110 Hz test) | Tie-breaker only. Interval rules are FOLKLORE, so off by default |
| Stereo | L/R correlation, full band and **below 150 Hz** (Gemini); side/mid ratio; mono-fold loss | Phase-inverted layers cancel when summed | Signature; mono safety for kicks; RAM (fold) |

**Measured locally** (aggregate only, read-only, random samples; Claude's survey):
- Of 80 short stereo one-shots, **59% had L/R correlation above 0.99** and 75% above 0.9. Only 4% were bit-identical. Median side/mid ratio was −23 dB. A correlation-plus-fold-loss test therefore finds far more fold candidates than a "dual-mono" test.
- Of 409 sampled files under 2 s, **41% were shorter than 400 ms**, 19% shorter than 200 ms and 6% shorter than 100 ms.

### Loudness for one-shots

- BS.1770 integrated loudness gates 400 ms blocks (75% overlap, absolute gate −70 LKFS, relative gate −10 LU). Incomplete blocks are not used (VERIFIED: [ITU-R BS.1770](https://www.itu.int/rec/R-REC-BS.1770), [EBU Tech 3341](https://tech.ebu.ch/docs/tech/tech3341.pdf)). So integrated loudness is **undefined under 400 ms** (INFERRED).
- Zero-padding makes the answer depend on the pad length; a 60 ms hit padded to 400 ms reads about 8 dB low (Gemini's arithmetic). **Don't pad.**
- pyloudnorm (MIT) raises an error for audio shorter than one block, and it has **no true-peak meter**; `normalize.peak` is a sample peak (VERIFIED, [source](https://github.com/csteinmetz1/pyloudnorm)).
- **Policy (both reviewers):**
  - Store hit loudness and true peak per file.
  - Never normalise imported copies by default; the importer's byte-copy path stays.
  - Use integrated LUFS only on rendered loops (§7).
- **How to apply gain on the device is UNKNOWN.** The writer emits slot `GAIN=48` in `project.work`, a value taken from reference files. That value's dB mapping, the Part track level and the AMP VOL curve are all uncaptured. Until a capture measures them, **select** for level agreement rather than correct for it.

---

## 2. Clustering and matching one-shots into kits

**Why plain clustering fails.** k-means over all one-shots groups kicks with kicks (both reviewers). Kits need complementary roles with a shared signature.

### Roles and tracks

| Track (generator) | Core role (Part default) | Variant roles (#64 locks, opt-in) |
| --- | --- | --- |
| 1 | kick | alt kick |
| 2 | snare | ghost snare (separate sample), alt snare |
| 3 | closed hat | open hat, alt hat |
| 4 | perc (clap, rim, shaker, tom) | second perc |

- **Sub-roles** come from cue words that #34 currently merges. Its `hat` cues include `ch`/`oh`; `perc` includes clap, rim, shaker and tom. Add an acoustic fallback only for generic labels: a generic hat splits on −20 dB decay.
- **Ghost labels are rare.** About 0.1% of local files are cued "ghost" (both surveys found about 23), so ghost snares are derived, not found.
- **#64 has landed planner code.** `ghostbreak.generator.variants` picks a second snare for velocity ≤ 54 and a second hat on every second hit. The kit solver feeds it real sub-roles through an adapter and does not replace it.
- **Open and closed hat on one track** give a natural choke *if* a new trig cuts the previous voice. Gemini says track monophony is established by the manual. Claude did not find that statement in the OS 1.40C text. **INFERRED**; settle it by sequencing an open hat then a closed hat one step apart on one Flex track.

### Assembly

1. **Gates:**
   - one-shot: duration ≤ 2 s (3 s for cymbals), no loop cue, a single onset via #22 (flams under 40 ms allowed)
   - not clipped
   - `measure_envelope().valid`
   - the per-pattern decay gate (§3)
   - optionally, a penalty for stereo kicks with correlation below 0.85 under 150 Hz (Gemini)
2. **Order:**
   1. kick
   2. snare conditioned on kick
   3. closed hat conditioned on kick and snare
   4. perc conditioned on kick, snare and hat
   5. variant roles last

   The order is FOLKLORE and cheap to change.
3. **Beam search** (width 8). Sort candidates by `(score desc, sha256 asc)`. Sample near-ties with an isolated `random.Random(seed)`. This keeps `select_samples`' row-order invariance.
4. **Score:**
   ```
   kit_score = Σ style_fit(role)
             + λc · cohesion        (− spread of signature features and within-role percentiles)
             + λp · pack_bonus      (shared nearest pack folder, weighted by pack completeness)
             − λm · masking         (band-ratio overlap kick/perc and snare/clap, snare energy < 90 Hz)
   ```
   - "Pack folder" means the file's parent folder in the index. Completeness is the number of distinct core roles (kick, snare, hat, perc) found in that folder, divided by 4.
   - The snare/clap term applies when track 4's chosen sub-role is `clap`. Otherwise it is the general mid-band overlap between snare and perc.
5. **Frozen calibration** (Gemini's concern, adopted). Within-role percentiles come from a **versioned, frozen** statistics file. Scores then don't drift as files are added; recompute only on demand.
6. **Diversity.** Greedy farthest-point selection or MMR (Gemini: α 0.25–0.45) over the kit signature vectors. By default, no kick or snare is reused across kits.
7. **Manifest.** Roles → (sha256, relative path, processing flags), plus seed, config hash, index hash, cache version and calibration version. The kit ID is the hash of the canonical manifest.

### Evaluating without a human

- **Synthetic CI.** Synthetic "families" (dark lo-fi vs bright clean) are never mixed. A matched kit outscores band-clashing and decay-clashing kits. Same seed gives the same kits; shuffled rows give the same kits.
- **Private pack recovery.** Hold out one role from a complete commercial pack and rank candidates from the whole library. Report recall@10 of same-pack candidates, or ROC-AUC on same-pack versus random kits (Gemini proposed shipping weight changes only above 0.70). Report aggregates only.
  - Gemini cited Lattner 2022 (SampleMatch, [arXiv:2208.01141](https://arxiv.org/abs/2208.01141)) as this method. Its positives are drum samples from the **same song**, not the same pack. Treat pack recovery as an **adaptation** (INFERRED), not a verified protocol.
- **Rendered mix checks** (Gemini):
  - most energy below 100 Hz comes from the kick track
  - active role levels are within ±12 dB
- **Human truth:** Michael's blind votes (§7).

---

## 3. Style-aware kit presets

**The only measurable part is tempo arithmetic.** Generator tempos are DnB 172, jungle 165, house 124 and groovier techno 132 BPM (`break-generator.md`). A 16th at 1X lasts 15/BPM s: about 87, 91, 121 and 114 ms. At #66's 1/2X and 1/4X scales a step is 2 or 4 sixteenths.

**Decay gate per pattern** (Claude's proposal; Gemini adopted it in critique):

> `decay_−20dB ≤ k × min_same_track_gap(pattern, role)`, with k ≈ 1.5.

The gap comes from the actual generated pattern, scaled by its tempo and scale. Kick and snare gaps are often 2–4 sixteenths, so a fixed "1.5 × 16th" rule over-rejects them. Longer samples are allowed, but they can be trimmed in the copy (#81).

Everything below is **FOLKLORE**. Presets should be JSON giving **within-role percentile targets** plus weights, each tagged `"source": "folklore"`, until Michael's ratings replace them. Gemini also proposed absolute ranges per style, such as kick f0, −20 dB decay, crest and centroid in kHz. Those are kept here only as readable descriptions, not as code constants, because they look measured and are not.

| Style | Kick | Snare | Hats | Perc / ghosts | Signature |
| --- | --- | --- | --- | --- | --- |
| DnB (172) | Tight, punchy, clean sub, short tail | Bright crack, top third of snares by centroid, tight tail | Short, crisp, bright | Rims, light ghosts (generator ghost probability 30%) | Clean, loud, low noise floor |
| Jungle (165) | Break-derived or short boomy kick | Break-derived, piccolo or pitched; ghosts from the *same* source matter most | Break-derived hat or ride texture | Many ghosts (55%), perc 40% | **Lo-fi**: shared bandwidth ceiling and noise floor |
| House (124) | 909/808-style, rounded, medium decay | Clap or clap-snare, mid centroid | Offbeat open hats allowed longer | Claps, shakers, congas (30%) | Warmer, moderate crest |
| Groovier techno (132) | 909-style, driven, low crest | Rim or clap more than snare | Darker, metallic, short | Heavy perc (65%) | Saturated, darker hats, mono low end |

Generator probabilities are VERIFIED from `break-generator.md`; the timbre descriptions are FOLKLORE.

Other styles, kept extensible through presets:
- breakbeat (120–135 BPM, jungle-like)
- UK garage (short rims, shuffled shakers)
- hip-hop (long kicks; slower tempos permit longer decays)
- halftime (long 808 sub)

---

## 4. Sources

### Local library (aggregate only; two independent read-only passes)

About **30,000** audio files across seven local roots.

| Source (generic) | Files | Format (sampled) | Shape |
| --- | ---: | --- | --- |
| A subscription-service download folder | ~12,800 | ~95–98% 44.1 kHz, ~98% 24-bit, ~99% stereo | **~51% loop-cued.** Gemini counted ~3,300 non-loop drum-cued files. Only 17 "ghost" cues |
| A commercial pack library | **65** | 44.1 kHz stereo, 24-bit | All one-shots; only 4 hats |
| A free-samples folder | ~15,000 | 79–84% 44.1 kHz, 12–18% 96 kHz, 3–4% 48 kHz; 40–47% mono | Largest one-shot pool and richest open/closed hat cues. A folder-name cue inflates "tom" counts, which overrides can fix |
| A drum-plugin library | ~1,850 | 71–75% 44.1 kHz, 25–29% 48 kHz | Mostly one-shots |
| Three hardware-sample-pack folders | ~240 | Mostly 44.1 kHz; one is 16-bit mono with ~27% 48 kHz | Curated one-shots, few kicks |

Ranges show where the two random samples differed.

**Implications:**
- **v0.1 wording (#28).** One of the two commercial sources named in #28 has only 65 files locally. Until more is downloaded, v0.1 draws almost entirely from the other.
- **The one-shot gate does real work,** given the loop share.
- **Resampling is mandatory.** The manual says a 48 kHz sample is "played back albeit at the wrong speed" (VERIFIED, OS 1.40C, file browser section). The importer's SciPy path handles it.
- **Supply.** Several thousand kick, snare and hat candidates. Open hats and rims are thin outside the free folder.

### Licensed sources (gated by #36; not legal advice)

**Splice** ([terms](https://splice.com/terms), updated 2 Nov 2026, read 13 Dec 2026). VERIFIED:
- a perpetual, non-exclusive right to use Sounds in music productions and creative works
- no sublicensing Sounds "in isolation as sound effects, loops"
- no redistributing them "in new sample packs"
- no transfer to third parties "except as incorporated into a New Recording or Creative Work"
- **§2.3.1.4(h)** forbids using Sounds "as source or training material for generative or other types of artificial intelligence models"

Gemini also cited a Splice licensing-FAQ URL that, on our check, served an unrelated support article. Its "virtual instruments" wording is therefore **unverified**.

**Loopmasters / Loopcloud** ([terms](https://loopmasters.com/cloud/terms_of_service), "last updated 27 Mar 2019"). VERIFIED:
- use "in combination with other sounds in music productions"
- "MAY NOT use the Sounds in isolation as sound effects or as loops"
- "expressly forbids resale, relicensing or other distribution"

Gemini cites `loopmasters.com/license` as confirming bans on sample-library or virtual-instrument use. That URL returned **404** on Claude's check, and the help-centre copy returned 403. **UNKNOWN**, for #36 to capture with a date.

**Questions for #36:**
- Is a private Octatrack project whose pool holds unmodified one-shots a "creative work"?
- Do private scoring weights fitted on kits containing licensed sounds fall under the AI clause?

**Rule until decided:** projects, kits and weights stay private.

### Free and open sources

| Source | Licence | Use |
| --- | --- | --- |
| Freesound, CC0 filter | Per sound: CC0 / CC-BY / CC-BY-NC (VERIFIED, [FAQ](https://freesound.org/help/faq/)) | Only third-party audio that could appear in public examples |
| Freesound One-Shot Percussive Sounds ([Zenodo 3665275](https://zenodo.org/records/3665275)) | Record says "Other (Attribution)". A per-clip licence file is referenced (README says `licenses.json`, file list shows `licenses.txt`). mirdata labels it CC BY-NC-SA 4.0. **Conflicting** | Audio is **1 s, downsampled to 16 kHz** (VERIFIED; Gemini's catch), so useless for hat brightness. Private calibration at most |
| E-GMD ([Magenta](https://magenta.withgoogle.com/datasets/e-gmd)) | CC BY 4.0 (VERIFIED) | Grooves, not one-shots |
| FSD50K ([Zenodo 4060432](https://zenodo.org/records/4060432)) | CC-BY compilation; clips include CC-BY-NC (VERIFIED) | Filter out NC; not drum-focused |
| Salamander Drumkit ([page](https://sfzinstruments.github.io/drums/salamander/)) | CC-BY-SA-3.0 (VERIFIED) | Private only; share-alike |
| Hydrogen drumkits | Per kit, mostly GPL, some CC0 ([manual](https://hydrogen-music.org/documentation/manual/manual_en_chunked/ch20.html)) | CC0 kits only |
| FreePats drums | Gemini: CC0. Claude could not confirm; the site refused automated fetches | **UNKNOWN**; check per kit |
| 99Sounds, MusicRadar SampleRadar | No redistribution (VERIFIED) | Not for anything public |

**Licence-free fallback:** a seeded numpy drum synth (#76). It produces owned audio for tests, demos and public examples, including whole synthetic "families" for cohesion tests.

---

## 5. Octatrack constraints

| Fact | Status | Source / how to settle |
| --- | --- | --- |
| Project RAM 85.5 MB shared by Flex slots and recorders; Flex slots "can be filled with 64 MB" by default | VERIFIED | Manual §8 |
| FLEX FORMAT: "24-BIT will retain the bit depth of 24-bit samples"; "16-BIT will convert 24-bit samples to 16-bit samples when loaded, meaning samples will occupy less Flex RAM" | VERIFIED | Manual §8.6.5 |
| Default FLEX FORMAT, and whether `project.work` `LOAD_24BIT_FLEX=0` (the value Ghostbreak writes) means 16-BIT | **UNKNOWN** | Gemini treated it as 16-bit and VERIFIED; Claude treats it as INFERRED. Toggle the menu, SAVE, diff `project.work`, and read the free RAM shown in the Flex list |
| Flex RAM capacity in minutes | Not stated in manual | Gemini's 8:28 / 5:39 used the **85.5 MB total**. On 64 MiB: ~6:20 at 16-bit stereo, ~4:14 at 24-bit stereo, double for mono (INFERRED) |
| Stereo costs 2× mono; 24-bit costs 1.5× 16-bit in RAM | INFERRED | Load mono vs stereo and 16 vs 24-bit copies, then read free RAM |
| Flex RAM charged for the whole file vs the trimmed region; behaviour when full | **UNKNOWN** | Load a long file trimmed short, and an over-budget project, in `<card-folder>` |
| 128 Flex and 128 Static slots per project; 8 recorders | VERIFIED | Manual §8 |
| 16- or 24-bit, 44.1 kHz WAV/AIFF, mono or stereo; 48 kHz plays "at the wrong speed" | VERIFIED | Manual §7.2.2 and file browser section |
| Pool folders "should contain a maximum of 1024 files or sub-folders" | VERIFIED | Manual §7.2.1. Shard `AUDIO/` per kit |
| Cards FAT16 or FAT32, "preferably FAT32" | VERIFIED | Manual §3.4.1 |
| Slot lists show 10 characters: SHORT SAMPLE NAME = BEG+END (first 5 + last 5, default), BEG ONLY or END ONLY | VERIFIED (Gemini raised it; Claude confirmed) | Manual, PERSONALIZE. Make names unique in first 5 + last 5 characters |
| Max filename or path length | **UNKNOWN** | Write 8/32/64/128-character names on a spare card |
| Audio pool is exclusive to a set, shared by its projects | VERIFIED | Manual §7.2 |
| `PATH=` relative to the project, forward slashes, `../AUDIO/…` | Cleanly sourced | `octatrack_file_format.md` §1, §3 |
| Device applies trim from `markers.work`; `trim_end` at `22 + 784·(slot−1) + 4` | Cleanly sourced plus milestone-1 check | Format notes §7. Re-pointing must rewrite the record |
| SAVE SAMPLE SETTINGS stores trim, slices and attributes in a linked file | VERIFIED | Manual §13.2.5. The `.ot` layout is from OctaChainer/OSSC |
| Parts: 4 per bank; each holds machine and slot assignments; patterns link to one Part (default Part 1) | VERIFIED | Manual §10.2 |
| Linking a Part: press `[PART]` for PART QUICK SELECT, choose with the arrows, `[YES]`; "quick-link … by keeping `[FUNC]` pressed" | VERIFIED (Claude, from the 1.40C text) | Manual §10.2.1. Gemini's `[PART]+[TRIG 1–4]` was not found |
| Whether a Part link takes effect immediately mid-pattern | **UNKNOWN** | Hardware: re-link while playing |
| Reload Part: `[FUNC]` + `[CUE]`; "SAVE PART FIRST" if unsaved | VERIFIED (Gemini right) | Manual §10.2.3 |
| Pattern change: with CHAIN AFTER = PAT.LEN (default), the playing pattern "will play to its end before the new pattern starts"; it can be set to a step count | VERIFIED | Manual §8.6.3. Mapping to `PATTERN_CHANGE_CHAIN_BEHAVIOR` is **UNKNOWN** |
| SILENCE TRACKS: silences tracks when changing to a pattern linked to a different Part | VERIFIED | Manual §8.6.3. Relevant to Part per kit |
| PURGE SAMPLES "will remove all unused samples from the project" (slot lists only) | VERIFIED | Manual §8.4.1. Whether lock-only slots count as used is **UNKNOWN**; Gemini says retained, as INFERRED |
| Track monophony (a new trig cuts the previous voice) | INFERRED | Gemini says established; Claude found no statement. Hardware: open → closed hat on one track |
| Sample lock = byte 31, slot − 1; Part Flex slot byte | VERIFIED on hardware | #6 capture 2 |
| Pattern Part byte `0x8EE7`: offset (field order, `roundtrip.py` label) and the value 0 (Part 1) | VERIFIED for 0 only | #6 capture 2. Writers leave it at 0 |
| Pattern Part byte `0x8EE7` with values 1–3 (Part switching) | **UNKNOWN** | Part-assignment capture in [parts-vs-sample-locks](parts-vs-sample-locks.md) |
| Sample lock plus VOL on the same step | **UNKNOWN** | #64 hardware check |
| Part saved/edited flag bytes `0x9B4AE`–`0x9B4B2` (`0x9B4B2` went `00`→`01` on save) | **UNKNOWN** | #62, `docs/existing-project.md`. Writers leave them untouched |

**RAM budget** (INFERRED; both reviewers agree slots, not RAM, usually bind):
- A median one-shot of about 0.45 s stereo is about 79 kB at 16-bit and about 119 kB at 24-bit.
- So 128 slots ≈ 10–15 MB, against 64 MB.
- RAM binds only with long tails (open hats, crashes, roomy snares), or if trimmed slots are charged as whole files.
- The writer still estimates both bit depths against a configurable budget.

---

## 6. Swap mechanisms on the device

| Mechanism | What changes | Performer action | Slots / RAM | Generator writes | Risk | Hardware test |
| --- | --- | --- | --- | --- | --- | --- |
| **A. Kit per bank** (recommended) | Bank *b* holds the same breaks; its 4+4 Parts carry kit *b*. Optional variant locks are remapped into bank *b*'s slot range | `[BANK]` then the pattern key. Starts at pattern end (CHAIN AFTER = PAT.LEN, VERIFIED); up to 16 bars for a 16-bar pattern | Core 4 per kit (16 kits = 64 slots); with variants ~7 per kit | Copied pattern data; Part Flex slot bytes per bank; optional byte-31 locks; `project.work` slots; `markers.work` trims | **Low** lock-free (captured bytes only). **Medium** with locks (lock + VOL uncaptured) | A01 → B01 → D01 while playing; 16-bar wait; Reload Part keeps kit; SAVE + CHANGE PROJECT; note free RAM |
| B. Part per kit (opt-in, lock-free only) | Patterns linked to Parts 1–4 holding 4 kits (`plan_grouped_kits`); or re-link the playing pattern | `[PART]`, arrows, `[YES]` (VERIFIED). Timing mid-pattern **UNKNOWN**. SILENCE TRACKS may apply | ≤ 4 kits per bank | Pattern byte `0x8EE7`; Part slot bytes, working and saved | Low for linked patterns. **Locks are stranded** after a Part change (INFERRED), so the writer must refuse locks. The saved/edited Part flag bytes `0x9B4AE`–`0x9B4B2` are **UNKNOWN** (#62); leave them untouched | Re-link while playing; listen for gaps and a stranded lock |
| C. Per-hit sample locks (#64) | Byte 31 per hit | Change pattern | Distinct locked slots | #64's `samplelocks` | Medium (lock + VOL uncaptured); every kit change rewrites every lock | #64's check |
| D. Sibling project in the same set (offline re-skin) | Only `project.work` paths and `markers.work` records; banks byte-identical | PROJECT → CHANGE. Latency and audio stop **UNKNOWN** (Gemini's "2–5 s" is unsourced) | Full 128 slots / 64 MB Flex per project | A new project folder; shared `AUDIO/` | Low | CHANGE between siblings, stopped and playing; time it |
| E. Slot re-pointing in a loaded project | Slot file changes everywhere | Manual load via the file browser or QUICK ASSIGN | — | — | High if done to a live project | Not recommended; D is the safe host-side form |
| F. Chains + STRT slices (#23) | Slice per hit | — | Few slots | Slice markers (**UNKNOWN**) | High | Deferred to #23 and #67 |

**Ranking:**
1. **A** lock-free now, with variant locks after #64's hardware check.
2. **D** for big or numerous kits and hand-edited projects.
3. **B** as an opt-in when 4 kits in one bank is enough, refused with locks.
4. **C** for variation inside a kit, not as the swap mechanism.
5. **E** never on a live project.
6. **F** deferred.

---

## 7. Listening test and A/B workflow

**Renderer.** A pure numpy function `render(break, kit, tempo)`:
- **Steps.** 15/BPM s at 1X, 30/BPM at 1/2X, 60/BPM at 1/4X (#66).
- **Micro-timing.** #65 ticks convert at 60/(BPM×96) s at 1X. Tick scaling at other scales is **UNKNOWN**, so use the 1X value and say so.
- **Velocity.** Through `velocity_to_amp_vol` and a documented proxy curve, labelled approximate.
- **One voice per track.** The previous voice is cut with a 2 ms fade.
- **Length.** Two loops plus the tail.

**Level matching:**
- Measure integrated BS.1770 loudness on each render; loops are seconds long, so the 400 ms blocks are fine.
- Normalise to −14 LUFS. The number is FOLKLORE; any fixed target works for matching.
- If either render exceeds −1 dBTP, attenuate **both** by the larger excess, so the pair stays at 0 LU (Gemini's fix, adopted).

**Blind sessions:**
- Each pair is the same break with kit X and kit Y.
- A seeded mapping to "1"/"2" is revealed only after the vote.
- Playback through `afplay`, or exported WAV pairs for a DAW.
- Votes: 1, 2, tie, or `x` (reject both, from Gemini).
- Tags from a fixed list: kick-mud, snare-weak, hat-harsh, incoherent, off-style, bad-decay, great.
- One repeated pair per session measures consistency (Claude).

**Log** (private JSONL):
- session, time, style, BPM, pattern seed, bars/scale
- kit IDs (manifest hashes), play order, vote, tags
- render, cache and calibration versions
- the feature-difference vector

No paths, pack names or audio.

**Learning.** Regularised Bradley–Terry: P(A ≻ B) = σ(wᵀ(φA − φB)).
- Fitted with `scipy.optimize` (L-BFGS-B), with L2 shrinkage towards the folklore prior w₀.
- Ties count as half; rejects are excluded.
- Weights stay private (see §4 and #36).
- Gemini estimates 30–50 votes per style are enough to personalise 8–12 weights (INFERRED).

**Synthetic tests:**
- click kits land on exact sample positions at every scale
- choke behaviour
- the ±0.2 LU match, including the peaky-kit case
- blind-map reproducibility
- JSONL schema
- a simulated rater with known w* is recovered

---

## 8. Tooling and licences

**Principle:** the runtime stays **numpy + scipy** (current `pyproject.toml`). Everything else is an optional extra behind an interface the tests don't need. Resampling uses SciPy or libsamplerate only.

| Tool | Gives | Weight | Code licence | Weights licence | Decision |
| --- | --- | --- | --- | --- | --- |
| numpy, SciPy | All v1 descriptors, K-weighting, true peak, `resample_poly`, L-BFGS-B | Installed | BSD-3 | — | **Core** |
| samplerate (libsamplerate) | Alternative resampler | Small | MIT binding / BSD-2 ([PyPI](https://pypi.org/project/samplerate/)) | — | Allowed |
| pyloudnorm | BS.1770 integrated loudness | Tiny | MIT (VERIFIED) | — | Optional; no true peak; errors under 400 ms |
| scikit-learn | Scaling, logistic regression, PCA | ~40 MB | BSD-3 | — | Optional (not needed for Bradley–Terry) |
| librosa | Spectral features, pYIN | ~100 MB with numba | ISC | — | **Reject.** Requires `soxr>=1.0.0` and `soundfile` (VERIFIED, [PyPI](https://pypi.org/project/librosa/); Gemini's catch, Claude initially missed it) |
| timbral_models | Perceptual hardness, warmth, and so on | Light | Apache-2.0 | — | **Do not install.** `install_requires` includes librosa and soundfile (VERIFIED). Borrow formulas only |
| essentia | Huge descriptor set | Medium–heavy | **AGPL-3.0** (VERIFIED) | MTG models CC BY-NC-SA / BY-NC-ND (MTG pages disagree) | **Reject** |
| PESTO | Light pitch | torch | **LGPL-3.0** (VERIFIED) | Ships with the package | **Reject**; the existing `ghostbreak.pitch` suffices |
| CREPE / torchcrepe | CNN pitch | TF / torch, heavy | MIT | Gemini: MIT; Claude: not found stated | Not needed |
| LAION-CLAP | 512-d audio and text embeddings | torch + ~0.6–2.3 GB | Repo CC0 | `lukewys/laion_clap` card **cc0-1.0**; `laion/larger_clap_music` card **apache-2.0** (both VERIFIED). Training set reportedly mixes CC-BY-NC Freesound clips (Gemini; INFERRED) | Optional phase 2 only, via `transformers`, **never** the `laion-clap` package (it requires librosa, VERIFIED) |
| msclap | Audio and text embeddings | torch | MIT | MS-PL | Skip |
| Wav2CLIP | 512-d audio embedding | torch, small | MIT | **Unstated**: README says weights are "open sourced" (Claude's check). Gemini says MIT | Unresolved; confirm before use |
| OpenL3 | 512/6144-d embeddings | TF2, heavy; ≥1 s window | MIT | CC BY 4.0 (attribution) | **Do not pip-install.** Its `setup.py` (main branch) requires librosa, soundfile and resampy (VERIFIED). Phase 2 only, loading the model directly |
| PANNs (`panns-inference`) | AudioSet tags (drum classes) and embeddings | torch + 327 MB | MIT | CC BY 4.0 ([Zenodo](https://zenodo.org/records/3987831)) | Optional; the package requires librosa (VERIFIED). Load the model directly |
| MERT | Music SSL embeddings | ~380 MB+ | — | **CC-BY-NC-4.0** (VERIFIED) | **Reject** |
| EnCodec / AudioCraft | Codec latents | torch | MIT | **CC-BY-NC-4.0** weights (VERIFIED by Gemini in two passes, `LICENSE_weights`) | **Reject** |
| Stable Audio Open 1.0 | VAE latents, generation | ~5 GB+ | — | Stability AI Community License: revenue-gated, revocable (VERIFIED) | **Reject** |
| soundfile / libsndfile | Audio I/O | Small | BSD-3 binding; **libsndfile LGPL** | — | Not used; Ghostbreak has its own WAV/AIFF reader in `ghostbreak.samples.audio` |

### Tracking table (GPL / AGPL / LGPL / NC / restricted)

| Item | Licence | Status |
| --- | --- | --- |
| python-soxr / libsoxr | LGPL-2.1-or-later | **Excluded** by project rule. Pulled in via librosa by timbral_models, laion-clap, panns-inference and openl3 |
| libsndfile (via soundfile) | LGPL-2.1-or-later | Not used |
| essentia | AGPL-3.0 | Not used |
| Essentia/MTG TF models | CC BY-NC-SA / BY-NC-ND | Not used |
| PESTO | LGPL-3.0 | Not used |
| MERT weights | CC-BY-NC-4.0 | Not used |
| AudioCraft / EnCodec weights | CC-BY-NC-4.0 | Not used |
| Stable Audio Open | Stability AI Community License (non-OSI, revenue-gated) | Not used |
| LAION-Audio-630K training data | Mixed, reportedly including CC-BY-NC | Flag if CLAP is ever opted into |
| Freesound One-Shot dataset | Conflicting (attribution vs BY-NC-SA); 16 kHz | Private calibration at most |
| FSD50K clips | Some CC-BY-NC | Filter to CC0/CC-BY |
| Salamander Drumkit | CC-BY-SA-3.0 | Private only |
| Hydrogen drumkits | Mostly GPL (per kit) | CC0 kits only |
| SciPy/NumPy wheel extras | libgfortran GPL-3.0+ with GCC exception; libquadmath LGPL-2.1+ | Already tracked in `docs/sample-import.md` |
| OpenL3, PANNs weights | CC BY 4.0 | Attribution if used |

---

## 9. Proposed issues

| Order | Slug | Title (short) | Depends on | Relates to (no overlap) |
| --- | --- | --- | --- | --- |
| 1 | #75 | **First.** Library-level timbre, loudness and stereo descriptors (numpy/scipy) | — | #9, #24, #25 |
| 1′ | #76 | Seeded numpy drum synth: shared fixtures and a licence-free kit | — | #36, #7 |
| 2 | #77 | Private SHA-256 descriptor cache, one-shot gate, sub-roles, frozen calibration | 1 | #34 (schema unchanged), #22, #64 |
| 3 | #78 | Kit manifest and ID, folklore style presets, #64 adapter | 2 | #38, #64 (adapter only), #28 |
| 4 | #79 | Seeded conditional kit search: gates, cohesion, masking, pack bonus, diversity | 3 | #66 (1/2X and 1/4X gaps), #28 |
| 5 | #80 | Offline renderer and level-matched blind A/B with private log | 1, 3 (or 1′) | #65, #66, #28 |
| 6 | #81 | Opt-in tail trim, mono fold, leading-silence report, display-safe names | 1 | #7/#27 (dither exists), #13, #21, #22, #65 |
| 7 | #82 | Same breaks across banks, one kit per bank, optional remapped locks | 3, 6 (`short_names`) | #6, #64 (reuses lock code), #74, #65, #62 (existing path only), #66, #16 |
| any | #83 | Re-skin by writing a sibling project in the same set | existing writer, importer and round-trip tools | #62/#51 path, #7, #16 |
| 8 | #84 | Private Bradley–Terry weights from votes | 2, 4, 5 | #28, #36 |

Hardware checks from #82, #83 and §5 should be folded into the existing #16 capture session (and #67's plan where p-locks are involved), not run separately.

---

## Where the two reviewers disagreed

| # | Topic | Claude | Gemini | Resolution |
| --- | --- | --- | --- | --- |
| 1 | Primary live swap | Kit per bank, lock-free | Tiered: Part per kit when lock-free, kit per bank with remapped locks when locks are used, re-pointing offline | **Kit per bank as the single default**, lock-free first, remapped #64 locks opt-in after hardware. Part per kit is opt-in with Gemini's lock guard |
| 2 | Kit size without locks | 6–8 roles while claiming "no locks" | Contradiction: 6–8 roles on 4 tracks need locks | **Gemini right.** Lock-free kit = 4 core roles; ghost notes by VOL |
| 3 | Part per kit composes with locks? | Claimed it composes | No: locks store absolute slots. Gemini tagged this VERIFIED | **Gemini's conclusion holds**, retagged INFERRED (Part switching with locks never captured). Writer refuses the combination |
| 4 | Part-switch gesture | Menu path UNKNOWN | `[PART]+[TRIG 1–4]` | **Manual 1.40C §10.2.1:** `[PART]` → arrows → `[YES]`, quick-link with `[FUNC]` held. Neither was exactly right. Mid-pattern timing still **UNKNOWN** |
| 5 | Reload Part key | Not given | `[FUNC]+[CUE]` | **Gemini right** (manual §10.2.3) |
| 6 | Track monophony | UNKNOWN | Established by manual | Not found in the 1.40C text by Claude. **INFERRED**, with a one-step hardware check |
| 7 | Flex bit depth and RAM times | 24-bit kept unless 16-BIT set; RAM arithmetic at 24-bit | `LOAD_24BIT_FLEX=0` = 16-bit load, VERIFIED; 8:28 / 5:39 times | Manual gives no times; Gemini's used 85.5 MB, not 64 MB. Key meaning **UNKNOWN** (capture). Both agree slots bind before RAM at typical lengths |
| 8 | Display names | ASCII ≤ 48 characters | 10-character display (BEG+END) | **Gemini right** (manual, PERSONALIZE). Names unique in first 5 + last 5 |
| 9 | RAM processing slice | Trim, fold, 16-bit dither | 16-bit dither already exists; prioritise leading silence and naming | **Gemini right on dither.** Merged slice: trim, fold, leading-silence *report* (trim opt-in), names |
| 10 | Cohesion statistics | Within-pool percentiles | Scores drift as files are added; add band ratios | **Both:** frozen, versioned calibration percentiles, plus four-band ratios for the masking term |
| 11 | Ghost-snare sample | Darker and quieter (soft strikes) | Shorter, equal or brighter (jungle/DnB ghosts) | Both FOLKLORE. **Default: same snare at low VOL**, which both accept. Separate-sample rule **unresolved**; style preset plus Michael's ratings decide |
| 12 | Phase-2 embedding | LAION-CLAP (CC0) | Wav2CLIP (MIT weights) or CLAP via `transformers` | **Unresolved.** Wav2CLIP weights licence unstated on Claude's check; CLAP training data reportedly includes NC clips. No embedding in v1 |
| 13 | Offline re-skin target | Sibling project, same set | Copy to a new set; re-pointing as first-class | **Sibling project in the same set** (shared pool, manual §7.2), with Gemini's byte-identical-banks acceptance test |
| 14 | Synth slice order | Last | Early, as shared fixtures | **Gemini right**: in parallel with the first slice |
| 15 | #62 dependency | Kit per bank depends on #62 | Fresh writer already writes 8 Part copies | **Gemini right**: #62 only for the existing-project path |
| 16 | Splice and Loopmasters sources | Terms pages cited; AI clause flagged | FAQ URL and `/license` URL | Gemini's two URLs did not resolve to licence text on Claude's check. Loopmasters library/instrument clause **UNKNOWN** for #36 |
| 17 | Freesound one-shot dataset | Licence conflict | Per-clip licences; 16 kHz | Both: per-clip file plus a conflicting mirdata label; 16 kHz confirmed |
| 18 | K-weighting test constant | "−20 dBFS sine reads −23.0" | Ambiguous peak vs RMS | **Gemini right**: specify peak amplitude 0.1 |
| 19 | SampleMatch as pack-recovery method | — | Cited as VERIFIED methodology | Its positives are same-song, not same-pack. Pack recovery is an adaptation (INFERRED) |

---

## Open questions for Michael

1. **Which local folders may the pipeline index?** The subscription downloads (mostly loops), the commercial pack library (65 files), the free-samples folder (largest one-shot pool, mixed rates), the drum-plugin library, the hardware-pack folders? Keep commercial and free pools in separate indexes?
2. **#28 wording.** One of the two named commercial sources has only 65 files locally. Should v0.1 still name both, or say "owned one-shots"?
3. **#36 licences:**
   - Is a private Octatrack project with licensed one-shots a "creative work" for you?
   - Do private scoring weights fitted on such kits stay private under Splice's AI clause?
   - May CC0 Freesound sounds be used for public examples, or synthesised audio only?
4. **Swap ergonomics.** Is a bank switch that takes effect at pattern end acceptable? For 16-bar patterns, should the project set CHAIN AFTER to a step count?
5. **Kit size.** 16 lock-free 4-slot kits, or fewer kits with variant roles (ghost snare, open hat, second perc) once #64 is hardware-checked?
6. **Processing.** May copies be tail-trimmed, folded to mono, and leading-silence-trimmed (opt-in), all recorded in the manifest?
7. **Listening.** Terminal `afplay` or WAV pairs in a DAW? How many pairs per session (10–20)?
8. **Style lore.** Do the §3 descriptions match your taste? Should jungle kits be lo-fi and break-derived?
9. **Hardware session (fold into #16):**
   - FLEX FORMAT ↔ `LOAD_24BIT_FLEX`, plus free-RAM readings (mono vs stereo, 16 vs 24-bit, trimmed long file, over-budget project)
   - open → closed hat on one track
   - A01 → B01 bank switch, including a 16-bar pattern
   - Part re-link while playing, with one locked hit
   - CHANGE PROJECT latency between sibling projects
   - long and odd filenames
