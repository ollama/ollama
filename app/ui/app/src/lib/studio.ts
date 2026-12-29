import type { Model } from "@/gotypes";
import { API_BASE } from "./config";
import type { ImageData } from "@/types/webview";

export const studioTasks = {
  vision: {
    name: "Images",
    title: "Analyze an image",
    submit: "Analyze image",
    feature: "vision",
    query: "",
    hint: "Use a vision model to describe an image, read text or answer a question.",
  },
  audio: {
    name: "Transcribe",
    title: "Transcribe audio",
    submit: "Transcribe",
    feature: "audio",
    query: "gemma4:e2b",
    hint: "Transcribe a recording in its original language or translate it.",
  },
  speech: {
    name: "Speech",
    title: "Text to speech",
    submit: "Generate speech",
    feature: "speech",
    query: "phonon",
    hint: "Choose a voice, listen to the result and save it as a WAV file.",
  },
  compare: {
    name: "Compare",
    title: "Compare meaning",
    submit: "Compare",
    feature: "embedding",
    query: "",
    hint: "Measure similarity between two inputs or generate a single embedding.",
  },
  decision: {
    name: "Decide",
    title: "Classify an input",
    submit: "Classify",
    feature: "decision",
    query: "",
    hint: "Ask a yes or no question, or provide a list of possible answers.",
  },
} as const;

export type StudioTask = keyof typeof studioTasks;
export const taskNames = Object.keys(studioTasks) as StudioTask[];
export type MediaKind = "image" | "audio" | "media";
export type StudioSearch = { task?: StudioTask; model?: string };
export function studioSearch(raw: Record<string, unknown>): StudioSearch {
  return {
    task: taskNames.find((task) => task === raw.task),
    model:
      typeof raw.model === "string" && raw.model.length <= 512
        ? raw.model
        : undefined,
  };
}

export function toolsFor(model: Model) {
  if (model.isCloud() || !model.digest) return [];
  const caps = model.capabilities ?? [];
  return taskNames.filter((task) => {
    if (!caps.includes(studioTasks[task].feature)) return false;
    if (task === "vision") return caps.includes("completion");
    if (task === "audio")
      return !caps.includes("embedding") && !caps.includes("decision");
    return true;
  });
}

// Keep explicit choices. Otherwise start with the smallest local download.
export function studioChoices(models: Model[], task: StudioTask) {
  return models
    .filter((model) => toolsFor(model).includes(task))
    .sort(
      (a, b) =>
        (a.size || Number.POSITIVE_INFINITY) -
        (b.size || Number.POSITIVE_INFINITY),
    );
}

export function mediaFor(
  task: StudioTask,
  model?: Model,
): MediaKind | undefined {
  if (task === "speech") return;
  if (task === "vision") return "image";
  if (task === "audio") return "audio";
  const image = model?.capabilities?.includes("vision");
  const audio = model?.capabilities?.includes("audio");
  return image && audio
    ? "media"
    : image
      ? "image"
      : audio
        ? "audio"
        : undefined;
}

export type StudioInput = { text: string; file?: ImageData };
export type StudioJob = {
  task: StudioTask;
  model: string;
  digest: string;
  inputs: StudioInput[];
  question?: string;
  labels?: string[];
  voice?: string;
  language?: string;
};
type Decision =
  | { type: "noul"; noul: number }
  | { type: "choice"; choice: string; probabilities: Record<string, number> };
export interface StudioResult {
  text?: string;
  audio?: Blob;
  embeddings?: number[][];
  answer?: Decision;
  load_duration?: number;
  prompt_eval_count?: number;
}

export const imagePrompts = [
  "Describe this image in detail.",
  "Extract all visible text exactly as it appears.",
  "Explain this chart, including the axes and main trends.",
];
export const imageLabels = ["Describe", "Read text", "Explain chart"];

export interface StudioDraft {
  first: StudioInput;
  second: StudioInput;
  question: string;
  labels: string;
  language: string;
  voice: string;
  model?: string;
  digest?: string;
  result?: StudioResult;
}

export function newStudioDraft(task: StudioTask, text?: string): StudioDraft {
  return {
    first: { text: text ?? (task === "vision" ? imagePrompts[0] : "") },
    second: { text: "" },
    question: "",
    labels: "",
    language: "",
    voice: "",
  };
}

export function draftForModel(
  task: StudioTask,
  model: Model,
  draft?: StudioDraft,
): StudioDraft {
  if (draft && draft.model === model.model && draft.digest === model.digest)
    return draft;
  return {
    ...(draft ?? newStudioDraft(task)),
    voice: "",
    result: undefined,
    model: model.model,
    digest: model.digest,
  };
}

export function decisionScores(answer: Decision) {
  if (answer.type === "noul")
    return [
      { label: "Yes", value: answer.noul },
      { label: "No", value: 1 - answer.noul },
    ];
  return Object.entries(answer.probabilities)
    .map(([label, value]) => ({ label, value }))
    .sort((a, b) => b.value - a.value);
}

export function cosineSimilarity(a: number[], b: number[]) {
  if (!a.length || a.length !== b.length) return;
  let dot = 0,
    aa = 0,
    bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  if (!aa || !bb) return;
  return Math.min(1, Math.max(-1, dot / Math.sqrt(aa * bb)));
}

export function asDataURL(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve(String(reader.result)));
    reader.addEventListener("error", () =>
      reject(new Error("Couldn’t read this file.")),
    );
    reader.readAsDataURL(file);
  });
}

// The engine streams PCM under a WAV header with unknown length. Restore the
// two size fields so media controls and the exported file can seek correctly.
export function finishSpeech(buffer: ArrayBuffer) {
  const view = new DataView(buffer);
  if (
    buffer.byteLength <= 44 ||
    view.getUint32(0) !== 0x52494646 ||
    view.getUint32(8) !== 0x57415645 ||
    view.getUint32(36) !== 0x64617461
  )
    throw new Error("The model didn’t return a playable WAV file.");
  view.setUint32(4, buffer.byteLength - 8, true);
  view.setUint32(40, buffer.byteLength - 44, true);
  return new Blob([buffer], { type: "audio/wav" });
}

export async function runStudio(
  job: StudioJob,
  signal: AbortSignal,
): Promise<StudioResult> {
  const response = await fetch(`${API_BASE}/api/v1/studio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    cache: "no-store",
    body: JSON.stringify({
      ...job,
      inputs: job.inputs.map((input) => ({
        text: input.text,
        data: input.file?.dataURL.split(",")[1],
      })),
    }),
  });
  if (!response.ok) {
    const failure = await response.json().catch(() => null);
    throw new Error(failure?.error || "Ollama couldn’t finish this task.");
  }
  if (job.task === "speech")
    return { audio: finishSpeech(await response.arrayBuffer()) };
  return response.json();
}
