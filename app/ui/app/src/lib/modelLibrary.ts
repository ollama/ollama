import { API_BASE, OLLAMA_DOT_COM } from "./config";
import { parseJsonlFromResponse } from "@/util/jsonl-parsing";

export interface LibraryItem {
  name: string;
  description: string;
  features: string[];
  sizes: string[];
  downloads?: string;
  context?: string;
}

export interface LibraryVariant {
  name: string;
  size: string;
  context?: string;
  input?: string;
  cloud: boolean;
}

export const downloadSizes = {
  "": "Any size",
  "8": "Up to 8 GB",
  "16": "Up to 16 GB",
  "32": "Up to 32 GB",
  "64": "Up to 64 GB",
  over64: "Over 64 GB",
};

const unitGB: Record<string, number> = {
  B: 1e-9,
  KB: 1e-6,
  MB: 1e-3,
  GB: 1,
  TB: 1000,
};

export function matchesDownloadSize(variant: LibraryVariant, limit: string) {
  if (!limit) return true;
  if (variant.cloud) return false;
  // A tag may serve different artifacts by platform. Respect the upper bound.
  const values = Array.from(
    variant.size.matchAll(/(\d+(?:\.\d+)?)\s*([KMGT]?B)\b/gi),
    ([, size, unit]) => Number(size) * unitGB[unit.toUpperCase()],
  );
  const max = Math.max(...values);
  return (
    Number.isFinite(max) &&
    (limit === "over64" ? max > 64 : max <= Number(limit))
  );
}

export interface LibraryFilters {
  q: string;
  source: string;
  feature: string;
  size: string;
  sort: string;
}

export const initialFilters: LibraryFilters = {
  q: "",
  source: "",
  feature: "",
  size: "",
  sort: "",
};

export function searchParams(filters: LibraryFilters, page = 1) {
  const params = new URLSearchParams();
  if (filters.q.trim()) params.set("q", filters.q.trim());
  if (filters.source) params.append("c", filters.source);
  if (filters.feature) params.append("c", filters.feature);
  if (filters.size) params.set("s", filters.size);
  if (filters.sort) params.set("o", filters.sort);
  if (page > 1) params.set("page", String(page));
  return params.toString();
}

export function libraryURL(name?: string) {
  if (!name) return OLLAMA_DOT_COM + "/search";
  const family = name.split(":")[0];
  const path = family.includes("/") ? family : "library/" + family;
  return (
    OLLAMA_DOT_COM + "/" + path.split("/").map(encodeURIComponent).join("/")
  );
}

async function libraryRequest(
  path: string,
  signal?: AbortSignal,
  body?: { model: string; digest?: string },
) {
  const response = await fetch(`${API_BASE}/api/v1/models/${path}`, {
    signal,
    cache: "no-store",
    ...(body && {
      method: path === "installed" ? "DELETE" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const result = await response.json().catch(() => null);
    throw new Error(
      result?.error || `Ollama returned ${response.status}. Please try again.`,
    );
  }
  return response;
}

export async function searchLibrary(
  filters: LibraryFilters,
  page: number,
  signal: AbortSignal,
): Promise<{ models: LibraryItem[]; more: boolean }> {
  return (
    await libraryRequest("catalog?" + searchParams(filters, page), signal)
  ).json();
}

export async function listVariants(
  name: string,
  signal: AbortSignal,
): Promise<LibraryVariant[]> {
  return (
    await libraryRequest("variants?model=" + encodeURIComponent(name), signal)
  ).json();
}

export async function manageModel(
  action: "unload" | "remove",
  model: string,
  digest: string,
) {
  await libraryRequest(action === "remove" ? "installed" : action, undefined, {
    model,
    digest,
  });
}

export interface ModelProgress {
  status: string;
  digest?: string;
  total?: number;
  completed?: number;
}

export async function* pullModel(
  model: string,
  signal?: AbortSignal,
  digest?: string,
): AsyncGenerator<ModelProgress> {
  const response = await libraryRequest("pull", signal, { model, digest });
  let success = false;
  for await (const event of parseJsonlFromResponse<
    ModelProgress & { error?: string }
  >(response)) {
    if (event.error) throw new Error(event.error);
    success = event.status === "success";
    yield event;
  }
  if (!success) throw new Error("Download interrupted. Try again to resume.");
}

export function installedKey(name: string) {
  return name
    .trim()
    .toLowerCase()
    .replace(/^library\//, "")
    .replace(/:latest$/, "");
}

export function publicName(name: string) {
  return /^(?:[\w][\w-]*\/)?[\w][\w.-]*(?::[\w][\w.-]*)?$/.test(name);
}

export function layerPercentage(progress?: ModelProgress) {
  if (!progress?.total || progress.total < 1) return undefined;
  return Math.min(
    100,
    Math.max(0, Math.floor(((progress.completed ?? 0) / progress.total) * 100)),
  );
}

// Ollama downloads model weights and small metadata files as separate layers.
// Avoid resetting a full weights bar to zero for a few bytes of configuration.
export function isMetadataLayer(progress?: ModelProgress) {
  return (
    !!progress?.total && progress.total > 0 && progress.total < 1024 * 1024
  );
}

export function downloadStatus(progress?: ModelProgress) {
  if (!progress) return "Starting download…";
  const text = progress.status.toLowerCase();
  if (text === "success") return "Finishing…";
  if (text.includes("manifest") && text.includes("pull"))
    return "Reading manifest…";
  if (text.includes("verif")) return "Verifying files…";
  if (text.includes("writing manifest")) return "Installing…";
  if (text.startsWith("pulling") || text.startsWith("downloading"))
    return isMetadataLayer(progress)
      ? "Downloading supporting files…"
      : "Downloading layer";
  return progress.status;
}
