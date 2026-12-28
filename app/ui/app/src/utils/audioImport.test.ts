import { afterEach, describe, expect, it, vi } from "vitest";
import { importRecording, isVoiceMemo, voiceWAV } from "./audioImport";
import { desktopFile, processFiles } from "./fileValidation";

function pcm(left: number[], right?: number[]) {
  return {
    numberOfChannels: right ? 2 : 1,
    sampleRate: 16000,
    length: left.length,
    getChannelData: (n: number) => Float32Array.from(n ? right! : left),
  };
}
afterEach(() => vi.unstubAllGlobals());
describe("Voice memo import", () => {
  it("only converts the compressed audio extensions we offer", async () => {
    expect(isVoiceMemo("memo.M4A")).toBe(true);
    expect(isVoiceMemo("note.mp3")).toBe(true);
    expect(isVoiceMemo("a.mp3.exe")).toBe(false);
    const file = new File(["voice"], "note.wav");
    expect(await importRecording(file)).toBe(file);
  });
  it("writes a mono 16 kHz WAV, mixes stereo and clips without wrapping", () => {
    const wave = new DataView(
      voiceWAV(pcm([1, -1, 1.3, -1.3, 1], [0, 0, 1.3, -1.3, -1])),
    );
    expect(wave.byteLength).toBe(54);
    expect(wave.getUint32(0)).toBe(0x52494646);
    expect(wave.getUint32(4, true)).toBe(46);
    expect(wave.getUint32(8)).toBe(0x57415645);
    expect(wave.getUint16(22, true)).toBe(1);
    expect(wave.getUint32(24, true)).toBe(16000);
    expect(wave.getUint16(34, true)).toBe(16);
    expect(wave.getUint32(40, true)).toBe(10);
    expect([0, 1, 2, 3, 4].map((i) => wave.getInt16(44 + 2 * i, true))).toEqual(
      [16384, -16384, 32767, -32768, 0],
    );
    expect(new DataView(voiceWAV(pcm([0.75]))).getInt16(44, true)).toBe(24576);
  });
  it("rejects oversized or invalid decoded data before reading channels", () => {
    const data = pcm([0]);
    expect(() => voiceWAV({ ...data, length: 16000 * 300 + 1 })).toThrow(
      "5 minutes",
    );
    expect(() => voiceWAV({ ...data, numberOfChannels: 6 })).toThrow("WAV");
    expect(() => voiceWAV({ ...data, sampleRate: 48000 })).toThrow("WAV");
    expect(() => voiceWAV(pcm([]))).toThrow("WAV");
  });
  it("bounds duration before allocating the decoder and releases the URL", async () => {
    const revoke = vi.fn();
    const context = vi.fn();
    const media = {
      duration: 301,
      onloadedmetadata: null as (() => void) | null,
      set src(_url: string) {
        this.onloadedmetadata?.();
      },
      removeAttribute: vi.fn(),
    };
    vi.stubGlobal("document", { createElement: () => media });
    vi.stubGlobal("URL", {
      createObjectURL: () => "blob:voice",
      revokeObjectURL: revoke,
    });
    vi.stubGlobal("OfflineAudioContext", context);
    const file = desktopFile({
      filename: "test.M4A",
      dataURL: "data:audio/mp4;base64,QUJD",
    });
    const result = await processFiles([file]);
    expect(result.errors[0].error).toMatch("5 minutes");
    expect(result.validFiles).toHaveLength(0);
    expect(context).not.toHaveBeenCalled();
    expect(revoke).toHaveBeenCalledWith("blob:voice");
  });
});
