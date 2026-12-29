import { describe, it, expect } from "vitest";
import { mediaType, isImageFile } from "./imageUtils";
import { isAudioFile } from "./fileValidation";

describe("attachment previews", () => {
  it("keeps image, WAV and document attachments separate", () => {
    expect(mediaType("audio.mix.WAV")).toBe("audio/wav");
    expect(isAudioFile("audio.mix.WAV")).toBe(true);
    expect(isImageFile("audio.mix.WAV")).toBe(false);
    expect(mediaType("Drawing.JpG")).toBe("image/jpeg");
    expect(isImageFile("scan.png")).toBe(true);
    expect(isImageFile("scan.png.html")).toBe(false);
    expect(mediaType("photo.svg")).toBeUndefined();
    expect(mediaType("png")).toBeUndefined();
    expect(mediaType("image.png.exe")).toBeUndefined();
  });
});
