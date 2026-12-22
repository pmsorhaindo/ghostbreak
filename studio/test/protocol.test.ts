import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { audioRequestName, readRegularFile, serveAudioRequest } from "../src/main/audioProtocol";
import { FOLDER_CHANNEL, RPC_CHANNEL, audioUrlForPath, cacheWavName } from "../src/shared/protocol";

const SHA = "a".repeat(64);

describe("audio cache URLs", () => {
  it("maps an absolute cache path to a gb-audio URL by file name only", () => {
    expect(audioUrlForPath(`/data/me/gb/studio-cache/${SHA}.wav`)).toBe(`gb-audio://cache/${SHA}.wav`);
    expect(audioUrlForPath(`C:\\cache\\${SHA}.wav`)).toBe(`gb-audio://cache/${SHA}.wav`);
  });

  it("rejects anything that is not <sha256>.wav", () => {
    expect(cacheWavName("/x/kick.wav")).toBeNull();
    expect(cacheWavName(`/x/${SHA}.wav.exe`)).toBeNull();
    expect(audioUrlForPath("")).toBeNull();
  });

  it("accepts only <sha256>.wav requests on the cache host", () => {
    expect(audioRequestName(`gb-audio://cache/${SHA}.wav`)).toBe(`${SHA}.wav`);
    expect(audioRequestName(`gb-audio://cache/..%2F${SHA}.wav`)).toBeNull();
    expect(audioRequestName(`gb-audio://cache/etc/passwd`)).toBeNull();
    expect(audioRequestName(`gb-audio://other/${SHA}.wav`)).toBeNull();
    expect(audioRequestName(`https://cache/${SHA}.wav`)).toBeNull();
    expect(audioRequestName("nonsense")).toBeNull();
  });
});

describe("audio cache files", () => {
  const url = `gb-audio://cache/${SHA}.wav`;
  let root: string;
  let cache: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "gb-audio-"));
    cache = join(root, "cache");
    mkdirSync(cache);
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  it("serves a regular file, also when the cache folder itself is a symlink", async () => {
    writeFileSync(join(cache, `${SHA}.wav`), "RIFF");
    symlinkSync(cache, join(root, "link"));
    for (const dir of [cache, join(root, "link")]) {
      const response = await serveAudioRequest(url, dir);
      expect(response.status).toBe(200);
      expect(response.headers.get("Access-Control-Allow-Origin")).toBe("*");
      expect(response.headers.get("Content-Type")).toBe("audio/wav");
      expect(await response.text()).toBe("RIFF");
    }
  });

  it("refuses a symlink that leaves the cache folder, and a directory", async () => {
    writeFileSync(join(root, "secret.txt"), "secret");
    symlinkSync(join(root, "secret.txt"), join(cache, `${SHA}.wav`));
    mkdirSync(join(cache, `${"b".repeat(64)}.wav`));
    expect((await serveAudioRequest(url, cache)).status).toBe(404);
    expect((await serveAudioRequest(`gb-audio://cache/${"b".repeat(64)}.wav`, cache)).status).toBe(404);
  });

  // The case where a symlink replaces the file after the lstat: the open itself must refuse it.
  it.skipIf(process.platform === "win32")("refuses to open a symlink or a directory", async () => {
    writeFileSync(join(root, "real"), "secret");
    symlinkSync(join(root, "real"), join(root, "swapped"));
    await expect(readRegularFile(join(root, "swapped"))).rejects.toMatchObject({ code: "ELOOP" });
    await expect(readRegularFile(cache)).rejects.toThrow("not a regular file");
    expect(Buffer.from(await readRegularFile(join(root, "real"))).toString()).toBe("secret");
  });

  it("answers a readable 404 for a missing file, a missing folder or a bad name", async () => {
    const missing = await serveAudioRequest(url, cache);
    expect(missing.status).toBe(404);
    expect(missing.headers.get("Access-Control-Allow-Origin")).toBe("*");
    expect((await serveAudioRequest(url, join(root, "nope"))).status).toBe(404);
    expect((await serveAudioRequest("gb-audio://cache/x.wav", cache)).status).toBe(404);
  });
});

describe("preload", () => {
  it("repeats the shared channel names exactly, because a sandboxed preload cannot import it", () => {
    const source = readFileSync(join(__dirname, "..", "src", "preload", "preload.ts"), "utf8");
    expect(source).toContain(`const RPC_CHANNEL = "${RPC_CHANNEL}";`);
    expect(source).toContain(`const FOLDER_CHANNEL = "${FOLDER_CHANNEL}";`);
  });
});
