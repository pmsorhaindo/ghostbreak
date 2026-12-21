# Padding policy (`pad_leading`)

**`pad_leading` stays off by default until the [#21](https://github.com/pmsorhaindo/ghostbreak/issues/21) blind listen decides.**

This is the product rule for Frontier 5 sample-processing recipes (#105). The
research write-up and listening protocol live in
[research/padding-vs-microtiming.md](research/padding-vs-microtiming.md).

## Default

- `Recipe.from_flags(...)` never emits a `pad_leading` op.
- An omitted or empty recipe (`{"schema": "ghostbreak.recipe", "version": 1, "ops": []}`, name `"default"`) does not pad.
- `process.preview` and `process.commit` report `"pad_leading": false` unless the caller opted in.
- Kit flags and planner defaults do not add padding.

Use micro-timing (±23 ticks at 1X) for timing offsets within a step. Place the
trig on the nearest free step and apply the signed offset. Do not pad to reach
further than micro-timing can.

## Opt-in

Add the recipe op explicitly:

```json
{"op": "pad_leading", "frames": 441}
```

or

```json
{"op": "pad_leading", "ms": 2.5}
```

Exactly one of `frames` (1–44100) or `ms` (up to 1000) is required. The op
prepends digital silence to a **processed copy**; source files are never
modified. When `leading_silence` ran earlier in the recipe, its reported onset
is shifted by the padding so it still describes the output. See
[sample-import.md](sample-import.md#recipes-105-f5-c-f5-d-f5-e-f5-f-f5-g).

Padding costs a slot when the padded copy is kept alongside the original
([slot assignment](slot-assignment.md), #23). Record the hit class, tempo and
reason whenever it is used.

## Criteria for flipping the default

The [#21](https://github.com/pmsorhaindo/ghostbreak/issues/21) blind listen
compares grid-exact (G), tick-rounded (T) and padded (P) hats at 120 and
174 BPM. **Result pending.**

Flip the default (or recommend padding for a named hit class and timing
target) only when:

1. Michael has completed the protocol in
   [research/padding-vs-microtiming.md](research/padding-vs-microtiming.md#michaels-blind-listen), and
2. P beats T on groove score in **at least 5 of 6 trials at both tempos**.

Otherwise keep tick rounding and leave `pad_leading` opt-in. A null / ABX
test alone is not enough to change the default; the decision needs the scored
blind listen above. Until that result is posted on #21, every recipe surface
(importer flags, `KitFlags.recipe`, `process.preview`, `process.commit`) must
keep padding off unless the caller asks for it.
