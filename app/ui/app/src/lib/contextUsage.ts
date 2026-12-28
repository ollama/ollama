import { isAudioFile } from "@/utils/fileValidation";
import type { Message } from "@/gotypes";
import { isImageFile } from "@/utils/imageUtils";

type Attachment = {
  filename: string;
  size?: number;
  data?: Uint8Array | number[] | string;
};
export type Draft = { content: string; attachments: Attachment[] };

// Count saved turns once per history change, independently of keystrokes.
export function createContextEstimator(
  history: Message[],
  vision: boolean,
  architecture?: string,
  editIndex?: number,
) {
  const saved = {
    messages: 0,
    reasoning: 0,
    tools: 0,
    images: 0,
    files: 0,
    draft: 0,
    imageCount: 0,
    audioCount: 0,
    fileCount: 0,
  };
  const tokens = (text?: string) => Math.ceil((text?.length ?? 0) / 4);
  // Match the server's fallback media budget. Actual image expansion depends on the processor.
  const imageTokens = /^qwen(2|25|3)vl/.test(architecture ?? "") ? 1024 : 768;
  function addFile(counts: typeof saved, file: Attachment) {
    if (isAudioFile(file.filename)) {
      counts.audioCount++;
      return;
    }
    if (isImageFile(file.filename)) {
      if (vision) {
        counts.imageCount++;
        counts.images += imageTokens;
      }
      return;
    }
    counts.fileCount++;
    const bytes =
      file.size ??
      (typeof file.data === "string"
        ? Math.floor(file.data.length * 0.75)
        : (file.data?.length ?? 0));
    counts.files += Math.ceil(bytes / 4) + tokens(file.filename) + 8;
  }
  const stop = Math.min(editIndex ?? history.length, history.length);
  for (let i = 0; i < stop; i++) {
    const m = history[i];
    if (m.role === "tool") saved.tools += tokens(m.content);
    else saved.messages += tokens(m.content) + 4;
    saved.reasoning += tokens(m.thinking);
    for (const call of m.tool_calls ?? [])
      saved.tools +=
        tokens(call.function.arguments) + tokens(call.function.name);
    for (const file of m.attachments ?? []) addFile(saved, file);
  }
  return (draft: Draft) => {
    const counts = { ...saved, draft: tokens(draft.content) };
    const previous = counts.images + counts.files;
    for (const file of draft.attachments) {
      const original =
        editIndex === undefined || file.data || file.size !== undefined
          ? undefined
          : history[editIndex]?.attachments?.find(
              (a) => a.filename === file.filename,
            );
      addFile(counts, original ?? file);
    }
    const pending = counts.draft + counts.images + counts.files - previous;
    return {
      ...counts,
      pending,
      total:
        counts.messages +
        counts.reasoning +
        counts.tools +
        counts.images +
        counts.files +
        counts.draft,
    };
  };
}

// The last step can be a model-specific limit such as 128,000 tokens.
export function contextOptions(maximum = 262144) {
  const limit = Math.min(maximum, 1 << 20);
  const steps = [
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288,
  ].filter((n) => n < limit);
  if (limit <= 4096 && limit > 2048) steps.unshift(2048);
  if (limit <= 2048 && limit > 1024) steps.unshift(1024);
  if (limit <= 1024 && limit > 512) steps.unshift(512);
  if (limit > 0) steps.push(limit);
  return steps.map((value) => ({
    value,
    label:
      value === 1 << 20
        ? "1M"
        : value % 1024 === 0
          ? value / 1024 + "k"
          : value < 1024
            ? String(value)
            : "Max",
  }));
}

export function contextLimit(
  running?: number,
  configured?: number,
  maximum?: number,
  override?: number,
) {
  const target = override || running || configured;
  if (!target || target <= 0) return maximum;
  return maximum && maximum > 0 ? Math.min(target, maximum) : target;
}

export function contextSummary(
  usage: { total: number; pending: number },
  listing: number,
  skill: number,
  lastRequest?: number,
) {
  const estimated = usage.total + listing + skill;
  const measured = lastRequest !== undefined;
  const total = measured ? lastRequest + usage.pending + skill : estimated;
  return {
    total,
    approximate: !measured || usage.pending > 0 || skill > 0,
    other: Math.max(0, total - estimated),
    overestimate: measured && estimated > total,
  };
}
