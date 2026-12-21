import { realpath, stat } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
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
 * Real path of the requested cache WAV, or null when it is missing, not a regular file,
 * or a symlink. A valid name alone does not prove the bytes live in the cache folder.
 */
export async function locateCacheWav(requestUrl: string, cacheDir: string): Promise<string | null> {
  const name = audioRequestName(requestUrl);
  if (name === null) return null;
  try {
    const expected = join(await realpath(cacheDir), name);
    const actual = await realpath(expected);
    if (actual !== expected || !(await stat(actual)).isFile()) return null;
    return actual;
  } catch {
    return null;
  }
}

/** Answers one `gb-audio://` request: the WAV, or a 404 the renderer can read. */
export async function serveAudioRequest(
  requestUrl: string,
  cacheDir: string,
  fetchFile: (fileUrl: string) => Promise<Response>,
): Promise<Response> {
  const path = await locateCacheWav(requestUrl, cacheDir);
  // The file can still be removed between the check and the read.
  const file = path === null ? null : await fetchFile(pathToFileURL(path).toString()).catch(() => null);
  const headers = new Headers(file?.headers);
  // Without this header the renderer sees a CORS failure instead of the status.
  headers.set("Access-Control-Allow-Origin", "*");
  if (file === null) return new Response("not found", { status: 404, headers });
  return new Response(file.body, { status: file.status, headers });
}
