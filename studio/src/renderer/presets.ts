import type { HitSpec, KitSpec } from "../shared/wire.js";

function hit(hit_id: string, frames: number, roles: string[], overrides: Partial<HitSpec> = {}): HitSpec {
  return { hit_id, frames, channels: 2, sample_rate: 44100, bits: 16, roles, path: null, ...overrides };
}

export interface KitPreset {
  id: string;
  label: string;
  kits: KitSpec[];
}

export function manyHits(count: number): HitSpec[] {
  return Array.from({ length: count }, (_, i) => hit(`hit/${String(i + 1).padStart(3, "0")}.wav`, 8000 + i * 100, []));
}

export const KIT_PRESETS: KitPreset[] = [
  {
    id: "break",
    label: "Break kit (kick, snare, hat, perc)",
    kits: [
      {
        name: "break-a",
        hits: [
          hit("kick/a.wav", 22050, ["kick"]),
          hit("snare/a.wav", 18000, ["snare"]),
          hit("hat/a.wav", 4000, ["hat"]),
          hit("perc/a.wav", 6000, ["perc"]),
        ],
      },
    ],
  },
  {
    id: "two-kits",
    label: "Two kits (one with a mono hit)",
    kits: [
      {
        name: "break-a",
        hits: [hit("kick/a.wav", 22050, ["kick"]), hit("snare/a.wav", 18000, ["snare"]), hit("hat/a.wav", 4000, ["hat"])],
      },
      {
        name: "break-b",
        hits: [
          hit("kick/b.wav", 20000, ["kick"]),
          hit("snare/b.wav", 16000, ["snare"], { channels: 1 }),
          hit("hat/b.wav", 3500, ["hat"]),
          hit("perc/b.wav", 5000, ["perc"]),
        ],
      },
    ],
  },
  {
    id: "oversized",
    label: "Oversized kit (70 hits, forces a chain split)",
    kits: [{ name: "big-pool", hits: manyHits(70) }],
  },
];

export type ParsedKits = { ok: true; kits: KitSpec[] } | { ok: false; error: string };

/** Syntax and shape only. The sidecar validates every field and reports the detail. */
export function parseKitsJson(text: string): ParsedKits {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (error) {
    return { ok: false, error: `Kit JSON is not valid: ${(error as Error).message}` };
  }
  if (!Array.isArray(value) || value.length === 0) {
    return { ok: false, error: "Kit JSON must be a non-empty array of kits." };
  }
  if (!value.every((kit) => typeof kit === "object" && kit !== null && !Array.isArray(kit))) {
    return { ok: false, error: "Each kit must be an object with name and hits." };
  }
  return { ok: true, kits: value as KitSpec[] };
}
