import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { resolveAudioRequest } from "../src/main/audioProtocol";
import { RPC_CHANNEL, audioUrlForPath, cacheWavName } from "../src/shared/protocol";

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

  it("serves only cache files from the cache folder", () => {
    expect(resolveAudioRequest(`gb-audio://cache/${SHA}.wav`, "/data/cache")).toBe(`file:///data/cache/${SHA}.wav`);
    expect(resolveAudioRequest(`gb-audio://cache/..%2F${SHA}.wav`, "/data/cache")).toBeNull();
    expect(resolveAudioRequest(`gb-audio://cache/etc/passwd`, "/data/cache")).toBeNull();
    expect(resolveAudioRequest(`gb-audio://other/${SHA}.wav`, "/data/cache")).toBeNull();
    expect(resolveAudioRequest(`https://cache/${SHA}.wav`, "/data/cache")).toBeNull();
    expect(resolveAudioRequest("nonsense", "/data/cache")).toBeNull();
  });
});

describe("preload", () => {
  it("repeats the shared channel name exactly, because a sandboxed preload cannot import it", () => {
    const source = readFileSync(join(__dirname, "..", "src", "preload", "preload.ts"), "utf8");
    expect(source).toContain(`const RPC_CHANNEL = "${RPC_CHANNEL}";`);
  });
});
