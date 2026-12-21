import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { AUDIO_HOST, AUDIO_SCHEME, CACHE_WAV_PATTERN } from "../shared/protocol.js";

/** Maps `gb-audio://cache/<sha256>.wav` to a file URL inside the cache folder, or null. */
export function resolveAudioRequest(requestUrl: string, cacheDir: string): string | null {
  let url: URL;
  try {
    url = new URL(requestUrl);
  } catch {
    return null;
  }
  if (url.protocol !== `${AUDIO_SCHEME}:` || url.hostname !== AUDIO_HOST) return null;
  const name = url.pathname.replace(/^\//, "");
  if (!CACHE_WAV_PATTERN.test(name)) return null;
  return pathToFileURL(join(cacheDir, name)).toString();
}
