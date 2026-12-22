export const RPC_CHANNEL = "studio:rpc";
export const FOLDER_CHANNEL = "studio:pick-folder";
export const AUDIO_SCHEME = "gb-audio";
export const AUDIO_HOST = "cache";

export const ALLOWED_METHODS = [
  "kit.layout",
  "kit.chain_preview",
  "pattern.render",
  "generate.candidates",
  "rating.pair",
  "rating.vote",
  "rating.list",
  "rating.summary",
  "prefs.fit",
  "prefs.get",
  "prefs.reload",
  "process.preview",
  "process.commit",
  "kits.genres",
  "kits.sources.list",
  "kits.sources.set",
  "kits.sources.scan",
  "kits.generate",
  "kits.list",
  "kits.get",
  "kits.delete",
  "kits.evaluate",
  "kits.rate",
  "kits.learn",
  "patterns.generate_family",
  "patterns.list",
  "patterns.delete",
  "patterns.audition",
  "combo.rate",
  "combo.ratings",
  "banks.preview_plan",
  "banks.build",
] as const;

export type AllowedMethod = (typeof ALLOWED_METHODS)[number];

export function isAllowedMethod(method: unknown): method is AllowedMethod {
  return typeof method === "string" && (ALLOWED_METHODS as readonly string[]).includes(method);
}

export interface RpcErrorPayload {
  code: number;
  message: string;
  detail?: string;
}

export type RpcEnvelope<T = unknown> =
  | { ok: true; result: T }
  | { ok: false; error: RpcErrorPayload };

export interface StudioBridge {
  rpc(method: string, params?: unknown): Promise<RpcEnvelope>;
  /** Opens the system folder picker. Resolves to null when it is cancelled. */
  pickFolder?(): Promise<string | null>;
}

export const CACHE_WAV_PATTERN = /^[0-9a-f]{64}\.wav$/;

export function cacheWavName(path: string): string | null {
  const name = path.split(/[\\/]/).pop() ?? "";
  return CACHE_WAV_PATTERN.test(name) ? name : null;
}

export function audioUrlForPath(path: string): string | null {
  const name = cacheWavName(path);
  return name === null ? null : `${AUDIO_SCHEME}://${AUDIO_HOST}/${name}`;
}
