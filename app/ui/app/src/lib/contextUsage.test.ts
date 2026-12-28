import { it, expect } from "vitest";
import { Message } from "@/gotypes";
import {
  contextOptions,
  contextLimit,
  createContextEstimator,
  contextSummary,
} from "./contextUsage";
import { reasoningChoices, reasoningValue } from "./reasoning";
it("accounts for files, image budgets and draft separately", () => {
  const history = [
    new Message({
      role: "user",
      content: "abcd",
      attachments: [{ filename: "img.png", data: "abc=" }],
    }),
    new Message({ role: "tool", content: "abcd" }),
  ];
  const draft = {
    content: "test",
    attachments: [
      { filename: "code.ts", data: new Uint8Array(100) },
      { filename: "photo.jpg" },
    ],
  };
  const estimate = createContextEstimator(history, true);
  const used = estimate(draft);
  expect(estimate({ content: "", attachments: [] })).toMatchObject({
    pending: 0,
    images: 768,
    fileCount: 0,
    tools: 1,
  });
  expect(estimate(draft)).toEqual(used);
  expect(used.images).toBe(1536);
  expect(used.tools).toBe(1);
  expect(used.fileCount).toBe(1);
  expect(used.pending).toBe(used.files + 1 + 768);
  expect(createContextEstimator(history, false)(draft).images).toBe(0);
  expect(
    createContextEstimator(history, true, "qwen3vl", 0)(draft).images,
  ).toBe(1024);
});
it("uses the active context, then the configured window up to the model maximum", () => {
  expect(contextLimit(8192, 32768, 65536)).toBe(8192);
  expect(contextLimit(8192, 32768, 65536, 16384)).toBe(16384);
  expect(contextLimit(8192, 32768, 65536, 131072)).toBe(65536);
  expect(contextLimit(undefined, 32768, 4096)).toBe(4096);
  expect(contextLimit()).toBeUndefined();
});
it("follows advertised reasoning choices, including false and custom levels", () => {
  const choices = reasoningChoices("custom", undefined, {
    values: [false, "deep", "max"],
    default: "deep",
  });
  expect(reasoningValue(choices, "boolean", false)).toBe(false);
  expect(reasoningValue(choices, "low", false)).toBe("deep");
  expect(reasoningValue(choices, "max", true)).toBe("max");
  expect(reasoningChoices("gpt-oss:20b")?.default).toBe("medium");
  expect(reasoningChoices("model")).toBeUndefined();
});

it("keeps WAV audio separate from text estimates", () => {
  const used = createContextEstimator(
    [],
    true,
  )({
    content: "",
    attachments: [{ filename: "recording.WAV", data: new Uint8Array(12000) }],
  });
  expect(used.audioCount).toBe(1);
  expect(used.files).toBe(0);
});

it("separates the unattributed part of a measured context from new images and skills", () => {
  const usage = { total: 915, pending: 768 };
  expect(contextSummary(usage, 30, 0, 512)).toMatchObject({
    total: 1280,
    other: 335,
    approximate: true,
    overestimate: false,
  });
  expect(contextSummary(usage, 30, 15)).toMatchObject({
    total: 960,
    other: 0,
    approximate: true,
  });
  expect(contextSummary({ total: 642, pending: 0 }, 0, 0, 512)).toMatchObject({
    total: 512,
    other: 0,
    approximate: false,
    overestimate: true,
  });
});

it("offers distinct steps ending at the advertised model limit", () => {
  expect(contextOptions().map((o) => o.label)).toEqual([
    "4k",
    "8k",
    "16k",
    "32k",
    "64k",
    "128k",
    "256k",
  ]);
  expect(contextOptions(128000).at(-1)).toEqual({
    value: 128000,
    label: "125k",
  });
  expect(contextOptions(65536).filter((o) => o.value >= 65536)).toHaveLength(1);
  expect(contextOptions(4096).map((o) => o.value)).toEqual([2048, 4096]);
  expect(contextOptions(8191).at(-1)).toEqual({ value: 8191, label: "Max" });
  expect(contextOptions(1048576).at(-1)?.label).toBe("1M");
});

it("accepts only compatible saved levels, including explicit Off, in a stable order", () => {
  const toggles = reasoningChoices("model", undefined, {
    values: [true, false],
    default: true,
  });
  expect(toggles?.values).toEqual([false, true]);
  expect(reasoningValue(toggles, "boolean", true, false)).toBe(false);
  expect(reasoningValue(toggles, "", false, "high")).toBe(true);
  const levels = reasoningChoices("gpt-oss:20b");
  expect(reasoningValue(levels, "low", false, "high")).toBe("high");
  expect(reasoningValue(levels, "none", false, false)).toBe("medium");
  expect(reasoningValue(undefined, "high", true, true)).toBeUndefined();
});

it("counts stored bytes without keeping the contents of an edited document in memory", () => {
  const file = { filename: "notes.txt", size: 4000 };
  const draft = { content: "", attachments: [file] };
  const messages = [
    new Message({ role: "user", attachments: [{ ...file, size: 8 }, file] }),
  ];
  const edited = createContextEstimator(messages, false, undefined, 0)(draft);
  expect(edited.files).toBe(1011);
  expect(edited.pending).toBe(edited.files);
  expect(
    createContextEstimator(messages, false)({ content: "", attachments: [] })
      .files,
  ).toBe(1024);
});
