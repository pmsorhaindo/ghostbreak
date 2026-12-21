import { constants } from "node:fs";
import { lstat, open } from "node:fs/promises";
import { join } from "node:path";
import { AUDIO_HOST, AUDIO_SCHEME, CACHE_WAV_PATTERN } from "../shared/protocol.js";

/** The `<sha256>.wav` name in a `gb-audio://cache/<sha256>.wav` URL, or null. Does not touch the disk. */
export function audioRequestName(requestUrl: string): string | null {
  let url: URL;
  try {
    url = new URL(requestUrl);
  } catch {
    return null;
  }
  if (url.protocol !== `${AUDIO_SCHEME}:` || url.hostname !== AUDIO_HOST) return null;
  const name = url.pathname.replace(/^\//, "");
  return CACHE_WAV_PATTERN.test(name) ? name : null;
}

/**
 * Reads a regular file and refuses a symlink in the last path part. The type check and the read use
 * the one open descriptor, so swapping the path in between changes nothing.
 */
export async function readRegularFile(path: string): Promise<Uint8Array<ArrayBuffer>> {
  // Windows has no O_NOFOLLOW; there only the lstat in readCacheWav refuses symlinks.
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    if (!(await file.stat()).isFile()) throw new Error("not a regular file");
    return new Uint8Array(await file.readFile());
  } finally {
    await file.close();
  }
}

/**
 * Bytes of the requested cache WAV, or null when it is missing, not a regular file, or a symlink.
 * A valid name alone does not prove the bytes live in the cache folder.
 */
export async function readCacheWav(requestUrl: string, cacheDir: string): Promise<Uint8Array<ArrayBuffer> | null> {
  const name = audioRequestName(requestUrl);
  if (name === null) return null;
  const path = join(cacheDir, name);
  try {
    // Checked before opening too, because opening a FIFO would block.
    return (await lstat(path)).isFile() ? await readRegularFile(path) : null;
  } catch {
    return null;
  }
}

/** Answers one `gb-audio://` request: the WAV, or a 404 the renderer can read. */
export async function serveAudioRequest(requestUrl: string, cacheDir: string): Promise<Response> {
  const bytes = await readCacheWav(requestUrl, cacheDir);
  // Without this header the renderer sees a CORS failure instead of the status.
  const headers = { "Access-Control-Allow-Origin": "*" };
  if (bytes === null) return new Response("not found", { status: 404, headers });
  return new Response(bytes, { headers: { ...headers, "Content-Type": "audio/wav" } });
}
