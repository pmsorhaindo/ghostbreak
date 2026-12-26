# Offline kit audition (#80)

Kits are judged by ear before anything goes to `<card-folder>`. This module
renders the same break with two kits, level-matches the pair, hides which is
which, and appends a private ratings record. Ratings feed later learning
(#84). README “rate” / “learn” remain outside v0.1 under #28 unless Michael
opts in; this issue only collects votes.

Samples, session folders and the ratings log stay under `data/private/`.
Nothing here is committed.

## Renderer

```python
from ghostbreak.audition import render
from ghostbreak.generator import generate_bank

break_ = generate_bank(seed=37, count=1)[0]
kit = {
    0: kick_samples,   # float mono/stereo
    1: snare_samples,
    2: hat_samples,
}
audio = render(break_, kit, tempo=165.0, scale="1X")
# audio.shape == (frames, 2), float64, 44.1 kHz
```

`render` is a pure function. Session I/O lives in the CLI layer.

### Hit timing

| Scale | Step length |
| --- | --- |
| 1X | 15 / BPM seconds |
| 1/2X | 30 / BPM seconds |
| 1/4X | 60 / BPM seconds |

These match #66 / Normal-mode scale arithmetic.

**Micro-timing (#65).** One tick at 1X is `60 / (BPM × 96)` seconds. Tick
scaling at 1/2X and 1/4X is **UNKNOWN** on MKII OS 1.40C. The renderer says
so in its module docstring and always uses the 1X tick duration.

### Approximate velocity → gain

Musical velocity (0–127) first goes through the existing
`velocity_to_amp_vol` (127 → amp VOL 64 = 0 dB; milestone 1 never boosts past
unity). The Octatrack VOL→gain curve is uncaptured, so the renderer applies a
documented **approximate** proxy:

```text
gain ≈ 10 ** ((amp_vol − 64) / 20)   # amp_vol 0 → silence, 64 → 1.0
```

Label every listening conclusion that depends on absolute level with this
caveat. Level matching (below) removes relative loudness as a confounder
between kits; it does not make the proxy exact.

### Preview-only lock approximations (#107 F4-F)

When `locks` are supplied to `render`, preview-only approximations apply for
`ptch` (pitch), `atk`/`hold`/`rel` (AHR envelope), `vol` (explicit AMP VOL)
and `rtrg`/`rtim` (retrig). All seven are **inferred** controls whose
byte-to-unit scaling is unverified on MKII OS 1.40C (`PREVIEW_ONLY_LOCK_KEYS` /
`RENDERER_PREVIEW_LOCKS`). Unlocked renders remain bit-identical.

### Track monophony

One voice per track. A new trig on the same track cuts the previous voice
with a **2 ms** linear fade starting at the new onset. This mirrors the
assumed Flex-track monophony (hardware check still open; see the kit-pipeline
research). Open→closed hat choke on one track is the intended listening test.

### Tracks

The renderer covers all eight tracks, 0 to 7 (`audition.render.TRACK_COUNT`). A
kit maps a track to float audio; a track without a voice is silent, and a trig
on a track index outside 0 to 7 is an error. `ROLE_BY_TRACK` names the kit role
behind each track:

| Track | Role | Source in a manifest kit |
| --- | --- | --- |
| 0–3 | `kick`, `snare`, `hat`, `perc` | the core entry of that role |
| 4–7 | `alt_kick`, `alt_snare`, `alt_hat`, `second_perc` | the variant of that role, else the core entry of track − 4 |

`audition.kit_voices.load_kit_voices` reads a kit's samples this way and leaves
them at their own level. The synthetic default for `pattern.render` is in
[rpc.md](rpc.md). Patterns that never trig tracks 4–7 render exactly as they did
when only tracks 0–3 existed (`RENDER_VERSION` is unchanged). The break-based
kit audition (`ghostbreak-audition`) still loads the core tracks only, because
generator breaks never trig the aux tracks.

### Length

Two full loops of the pattern, then the longest remaining voice tail after
the second loop.

## Level matching

Integrated loudness follows BS.1770 / EBU R128 gating in SciPy:

1. K-weight with the public helper from #75 (`apply_k_weighting`).
2. 400 ms blocks, 75% hop (100 ms), incomplete trailing blocks discarded.
3. Absolute gate −70 LKFS; relative gate −10 LU below the absolute-gated mean.
4. Integrated = −0.691 + 10·log10(mean of relative-gated mean-squares).

Both renders are normalised to **−14 LUFS**. If either then exceeds
**−1 dBTP** (4× oversampled true peak), **both** are attenuated by the larger
excess so the pair stays level-matched. pyloudnorm (MIT) is an optional extra
only; the default path does not need it.

## Blind sessions (`ghostbreak-audition`)

```bash
# Synthetic dry run (click kits, no pool)
ghostbreak-audition --seed 7 --pairs 4 --synthetic --export-only

# Real kits from data/private/kits/ + a sample pool
ghostbreak-audition --seed 7 --pairs 4 --kits kit-a kit-b kit-c --pool /path/to/pool
```

Workflow:

1. Build a private session folder under `data/private/audition-sessions/`.
2. For each trial, render kit X and kit Y on the same break, level-match, and
   export `pair_NN_1.wav` / `pair_NN_2.wav`.
3. A seeded blind mapping (`blind_mapping.json`) assigns kits to labels
   `"1"` / `"2"`. It is revealed **only after** the vote.
4. **Primary listening path:** open the WAV pair in a DAW (decision from
   Michael, 13 Dec 2026). Optional `--afplay` uses macOS `afplay`.
5. Vote `1`, `2`, `t` (tie) or `x` (reject both). Optional tags from the fixed
   list: `kick-mud`, `snare-weak`, `hat-harsh`, `incoherent`, `off-style`,
   `bad-decay`, `great`.
6. Each session of N unique pairs includes **exactly one** repeated pair
   (same kits, same break; order re-randomised) to measure consistency.
7. Append a JSONL record to `data/private/ratings/kit-ab.jsonl`.

Stdin is read through an injectable function so tests can drive the CLI
without a TTY.

### Pattern audition

`ghostbreak-audition patterns` rates `PatternDocument` pairs instead of kits and
`ghostbreak-learn --space pattern` fits them. See
[pattern-ratings.md](pattern-ratings.md#command-line).

### Ratings log

Each line is JSON with:

- session ID, UTC timestamp, style, BPM, pattern seed, bars, scale
- both kit IDs (manifest hashes), play order (`[id_for_1, id_for_2]`), vote, tags
- render version, LUFS target
- descriptor cache and calibration versions
- feature-difference vector `φA − φB` (ordered `#77` calibration fields × core roles)

The CLI reads descriptors from `data/private/sample-features.json` (override
with `--features`) and fails if the file is missing, so real sessions never log
all-zero differences by accident; a warning lists any kit core sample without a
descriptor row. `--synthetic` generates distinct per-kit descriptors instead.
`ghostbreak-learn` warns when every logged difference is all zeros.

The log holds **no paths, pack names or audio**. Schema validation rejects
any path-like string (`/`, `\`, `..`, or a drive letter such as `C:`). `scale`
is checked against the fixed list `1X`, `1/2X`, `1/4X` instead.

## Hardware assumptions

| Assumption | Status |
| --- | --- |
| Step lengths at 1X / 1/2X / 1/4X | From #66 / manual Normal scale arithmetic |
| 1X tick = 60/(BPM×96) s | Manual 1/384 note grid |
| Tick scaling at 1/2X and 1/4X | **UNKNOWN** on 1.40C — renderer uses 1X |
| Amp VOL → gain | **UNKNOWN** — approximate proxy only |
| One voice per Flex track (new trig cuts previous) | Assumed / INFERRED — confirm with open→closed hat |
| Writer amp VOL 64 = 0 dB, no boost past unity | Milestone-1 writer policy |

## Related

- Depends on #75 (K-weighting) and #78 (kit manifests).
- Related: #65 (groove), #66 (scale), #37 (breaks), #28 (rating outside v0.1).
- Feeds #84 (weight fitting from this log).
