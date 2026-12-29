import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cosineSimilarity,
  decisionScores,
  draftForModel,
  finishSpeech,
  mediaFor,
  newStudioDraft,
  runStudio,
  studioSearch,
  studioChoices,
  toolsFor,
} from "./studio";
import type { Model } from "@/gotypes";

function model(capabilities: string[], remote = false) {
  return {
    model: "test",
    capabilities,
    digest: "v1",
    isCloud: () => remote,
  } as Model;
}
afterEach(() => vi.unstubAllGlobals());
describe("Studio", () => {
  it("never sends or truncates a reply when preparing a speech draft", () => {
    const reply = "é".repeat(4097);
    const draft = newStudioDraft("speech", reply);
    expect(draft.first.text).toBe(reply);
    expect(newStudioDraft("speech").first.text).toBe("");
    expect(newStudioDraft("vision").first.text).toContain("image");
    expect(draft.result).toBeUndefined();
  });
  it("selects only the operations the installed model supports", () => {
    expect(toolsFor(model(["vision", "completion", "audio"]))).toEqual([
      "vision",
      "audio",
    ]);
    expect(toolsFor(model(["vision", "audio", "embedding"]))).toEqual([
      "compare",
    ]);
    expect(toolsFor(model(["vision", "audio", "decision"]))).toEqual([
      "decision",
    ]);
    expect(toolsFor(model(["speech"]))).toEqual(["speech"]);
    expect(toolsFor(model(["image"]))).toEqual([]);
    expect(toolsFor(model(["completion", "vision"], true))).toEqual([]);
    expect(
      toolsFor({ ...model(["speech"]), digest: undefined } as Model),
    ).toEqual([]);
    expect(mediaFor("compare", model(["embedding", "vision", "audio"]))).toBe(
      "media",
    );
    expect(mediaFor("compare", model(["embedding"]))).toBeUndefined();
    expect(studioSearch({ task: "unknown", model: 23 })).toEqual({
      model: undefined,
      task: undefined,
    });
  });
  it("puts the smallest compatible local model first without changing the inventory", () => {
    const large = Object.assign(model(["completion", "vision", "audio"]), {
      size: 8500,
    });
    const small = Object.assign(model(["vision", "completion"]), {
      size: 1700,
    });
    const remote = Object.assign(model(["vision", "completion"], true), {
      size: 5,
    });
    const unknown = model(["completion", "vision"]);
    const models = [large, remote, unknown, small];
    expect(studioChoices(models, "vision")).toEqual([small, large, unknown]);
    expect(studioChoices(models, "audio")).toEqual([large]);
    expect(models[0]).toBe(large);
  });
  it("keeps a model per tool and drops stale results on a version change", () => {
    const shared = Object.assign(model(["vision", "audio", "completion"]), {
      model: "large",
    });
    const small = Object.assign(model(["vision", "completion"]), {
      model: "small",
    });
    const image = draftForModel("vision", small);
    image.result = { text: "red" };
    const sound = draftForModel("audio", shared);
    expect(sound.model).toBe("large");
    expect(draftForModel("vision", small, image)).toBe(image);
    small.digest = "v2";
    const updated = draftForModel("vision", small, image);
    expect(updated.model).toBe("small");
    expect(updated.digest).toBe("v2");
    expect(updated.first).toBe(image.first);
    expect(updated.result).toBeUndefined();
  });
  it("shows a real cosine score without converting it into a probability", () => {
    expect(cosineSimilarity([1, 0], [1, 1])).toBeCloseTo(Math.SQRT1_2);
    expect(cosineSimilarity([0, 2], [0, -1])).toBe(-1);
    expect(cosineSimilarity([1, 0], [0, 1])).toBe(0);
    expect(cosineSimilarity([0, 0], [0, 1])).toBeUndefined();
    expect(cosineSimilarity([2], [1, 2])).toBeUndefined();
  });
  it("keeps decision labels and yes/no scores", () => {
    expect(decisionScores({ type: "noul", noul: 0.25 })).toEqual([
      { label: "Yes", value: 0.25 },
      { label: "No", value: 0.75 },
    ]);
    expect(
      decisionScores({
        type: "choice",
        choice: "other",
        probabilities: { help: 0.08, other: 0.92 },
      })[0].label,
    ).toBe("other");
  });
  it("finishes a streamed WAV without touching the actual samples", async () => {
    const header = new Uint8Array(52);
    const bytes = new TextEncoder();
    header.set(bytes.encode("RIFF"), 0);
    header.set(bytes.encode("WAVE"), 8);
    header.set(bytes.encode("data"), 36);
    header[50] = 99;
    const wave = finishSpeech(header.buffer);
    expect(wave.type).toBe("audio/wav");
    const parsed = new DataView(await wave.arrayBuffer());
    expect(parsed.getUint32(4, true)).toBe(44);
    expect(parsed.getUint32(40, true)).toBe(8);
    expect(parsed.getUint8(50)).toBe(99);
    expect(() => finishSpeech(new ArrayBuffer(16))).toThrow("WAV");
  });
  it("sends input bytes without including the filename or the original path", async () => {
    const mock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ text: "test" })));
    vi.stubGlobal("fetch", mock);
    const file = {
      filename: "private name.jpg",
      path: "/private/example",
      dataURL: "data:image/jpeg;base64,QUJD",
    };
    const signal = new AbortController().signal;
    const result = await runStudio(
      {
        task: "vision",
        model: "model",
        digest: "one",
        inputs: [{ text: "Describe", file }],
      },
      signal,
    );
    expect(result.text).toBe("test");
    const [url, opts] = mock.mock.calls[0];
    expect(url).toMatch(/\/api\/v1\/studio$/);
    expect(opts.signal).toBe(signal);
    expect(JSON.parse(opts.body).inputs).toEqual([
      { text: "Describe", data: "QUJD" },
    ]);
  });
});
