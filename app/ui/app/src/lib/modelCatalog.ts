import { contextLimit } from "./contextUsage";
import { formatBytes } from "./formatBytes";
import { installedKey } from "./modelLibrary";
import type { Model } from "@/gotypes";
import {
  isCloudName,
  type ModelRecommendation,
  type ModelDetails,
  type RunningModel,
} from "@/api";

export function catalogKey(name: string) {
  const key = name.trim().toLowerCase();
  return isCloudName(key) ? key.replace(/-cloud$/, ":cloud") : key;
}

export function findRunningModel(
  models: RunningModel[] | undefined,
  name: string,
) {
  const target = installedKey(name);
  return models?.find((m) => installedKey(m.name) === target);
}

export const features = {
  tools: "Tools",
  vision: "Vision",
  audio: "Audio",
  thinking: "Reasoning",
} as const;
export const featureNames: Record<string, string> = {
  ...features,
  speech: "Speech",
  image: "Image generation",
  embedding: "Embedding",
  decision: "Decision",
  cloud: "Cloud",
  "image generation": "Image generation",
};
export const modelSources = {
  "": "All models",
  local: "Local",
  cloud: "Cloud",
};
export const catalogFeatures = {
  "": "All features",
  ...features,
  embedding: featureNames.embedding,
  decision: featureNames.decision,
};

export function installedRows(
  models: Model[],
  running: RunningModel[] | undefined,
  term: string,
  source: string,
  feature: string,
) {
  const match = term.trim().toLowerCase();
  return models.filter((model) => {
    const remote = model.isCloud();
    if (source === "cloud" && !remote) return false;
    if (source === "local" && remote) return false;
    if (
      source === "running" &&
      (remote || !findRunningModel(running, model.model))
    )
      return false;
    const caps = model.capabilities ?? [];
    if (feature && !caps.includes(feature)) return false;
    if (!match) return true;
    return [
      model.model,
      model.format,
      model.parameterSize,
      model.quantization,
      ...caps,
      ...caps.map((key) => featureNames[key]),
    ]
      .join(" ")
      .toLowerCase()
      .includes(match);
  });
}

export type ModelSource = "All" | "Installed" | "Cloud";

export function catalogRows(
  models: Model[],
  cloud: Model[],
  featured: ModelRecommendation[],
  query: string,
  source: ModelSource,
  feature: string,
  running?: RunningModel[],
  inspected?: { name: string; details: ModelDetails; contextLength?: number },
) {
  const rows = new Map<string, Model>();
  const suggestions = new Map(featured.map((m) => [catalogKey(m.model), m]));
  for (const model of [...models, ...cloud]) {
    const id = catalogKey(model.model);
    const existing = rows.get(id);
    if (
      !existing ||
      (!existing.capabilities?.length && model.capabilities?.length)
    )
      rows.set(id, model);
  }
  const term = catalogKey(query);
  return Array.from(rows.values()).flatMap((model) => {
    const key = catalogKey(model.model);
    const details =
      inspected && catalogKey(inspected.name) === key
        ? inspected.details
        : undefined;
    const remote = model.isCloud() || !!details?.remote;
    const installed = !remote && !!model.digest;
    if (
      (source === "Installed" && !installed) ||
      (source === "Cloud" && !remote)
    )
      return [];
    const suggestion = suggestions.get(key);
    const supported = new Set(
      details?.capabilities?.length
        ? details.capabilities
        : (model.capabilities ?? []),
    );
    if (
      details?.thinking?.values?.length ||
      suggestion?.thinking?.values?.length
    )
      supported.add("thinking");
    if (feature && !supported.has(feature)) return [];
    const capabilities = Object.entries(features)
      .filter(([id]) => supported.has(id))
      .map(([, name]) => name);
    if (
      term &&
      ![catalogKey(model.model), model.model, ...capabilities]
        .join(" ")
        .toLowerCase()
        .includes(term)
    )
      return [];
    const loaded = installed
      ? findRunningModel(running, model.model)
      : undefined;
    const override = details && !remote ? inspected?.contextLength : undefined;
    const context = contextLimit(
      loaded?.context_length,
      details?.contextLimit || suggestion?.context_length,
      details?.maximum,
      override,
    );
    const size = installed && model.size ? formatBytes(model.size) : undefined;
    const tag = remote
      ? "Cloud"
      : loaded
        ? "In memory"
        : installed
          ? size || "Installed"
          : "Download";
    const hint = [
      tag,
      context
        ? (context >= 1048576
            ? context / 1048576 + "M"
            : Math.round(context / 1024) + "K") + " context"
        : "",
      ...capabilities,
    ]
      .filter(Boolean)
      .join(" · ");
    return [
      { model, hint, description: suggestion?.description, installed, remote },
    ];
  });
}
