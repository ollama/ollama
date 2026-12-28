import {
  ChatResponse,
  ChatsResponse,
  ChatEvent,
  DownloadEvent,
  ErrorEvent,
  InferenceComputeResponse,
  ModelCapabilitiesResponse,
  Model,
  ChatRequest,
  Settings,
  User,
} from "@/gotypes";
import { parseJsonlFromResponse } from "./util/jsonl-parsing";
import { ollamaClient as ollama } from "./lib/ollama-client";
import type { ModelResponse } from "ollama/browser";
import { parseBalance, parseUsage, type UsageRange } from "./lib/cloudReports";
import { API_BASE, OLLAMA_DOT_COM } from "./lib/config";
import type {
  ClaudeDesktopStatus,
  CodexDesktopModelsSettingsResult,
} from "./types/webview";

// Extend Model class with utility methods
declare module "@/gotypes" {
  interface Model {
    isCloud(): boolean;
    capabilities?: string[];
    size?: number;
    chat?: boolean;
    parameterSize?: string;
    quantization?: string;
    format?: string;
    remote?: boolean;
  }
}

Model.prototype.isCloud = function (): boolean {
  return !!this.remote || isCloudName(this.model);
};

// Keep tagged names in sync with internal/modelref, including registries with a port.
export function isCloudName(name: string) {
  return /:(?:[^:/]+-)?cloud$/i.test(name.trim());
}

async function cloudReport(path: string, signal: AbortSignal) {
  const response = await fetch(`${API_BASE}/api/${path}`, {
    signal,
    cache: "no-store",
  });
  if (response.status === 429)
    throw new Error("Too many requests. Try again later.");
  if (!response.ok) throw new Error("Cloud report unavailable");
  return response.json();
}

export async function getCloudBalance(signal: AbortSignal) {
  return parseBalance(await cloudReport("balance", signal));
}

export async function getCloudUsage(range: UsageRange, signal: AbortSignal) {
  return parseUsage(
    await cloudReport("usage?range=" + range + "&group_by=model", signal),
    range,
  );
}

export type CloudStatusSource = "env" | "config" | "both" | "none";
export interface CloudStatusResponse {
  disabled: boolean;
  source: CloudStatusSource;
}

export interface IntegrationStatus {
  id: string;
  name: string;
  description: string;
  installed?: boolean;
  command?: string;
}

export type IntegrationStatuses = IntegrationStatus[];

export async function getIntegrationStatuses(): Promise<IntegrationStatuses> {
  const response = await fetch(`${API_BASE}/api/v1/integrations`);
  if (!response.ok) {
    throw new Error(`Failed to fetch integration statuses: ${response.status}`);
  }
  return response.json();
}

async function getDesktopModelSettings<T>(
  integration: string,
  catalog: boolean,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(
    `${API_BASE}/api/v1/integrations/${integration}/models?catalog=${catalog}`,
    { signal },
  );
  if (!response.ok) {
    throw new Error(
      `Failed to fetch ${integration} model settings: ${response.status}`,
    );
  }
  return response.json();
}

export function getClaudeDesktopModelsSettings(
  catalog: boolean,
  signal?: AbortSignal,
) {
  return getDesktopModelSettings<ClaudeDesktopStatus>(
    "claude-desktop",
    catalog,
    signal,
  );
}

export function getCodexDesktopModelsSettings(
  catalog: boolean,
  signal?: AbortSignal,
) {
  return getDesktopModelSettings<CodexDesktopModelsSettingsResult>(
    "chatgpt",
    catalog,
    signal,
  );
}

// Helper function to convert Uint8Array to base64
function uint8ArrayToBase64(uint8Array: Uint8Array): string {
  const chunkSize = 0x8000; // 32KB chunks to avoid stack overflow
  let binary = "";

  for (let i = 0; i < uint8Array.length; i += chunkSize) {
    const chunk = uint8Array.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }

  return btoa(binary);
}

export async function fetchUser(): Promise<User | null> {
  const response = await fetch(`${API_BASE}/api/me`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
  });

  if (response.ok) {
    const userData: User = await response.json();

    if (userData.avatarurl && !userData.avatarurl.startsWith("http")) {
      userData.avatarurl = `${OLLAMA_DOT_COM}${userData.avatarurl}`;
    }

    return userData;
  }

  if (response.status === 401 || response.status === 403) {
    return null;
  }

  throw new Error(`Failed to fetch user: ${response.status}`);
}

export async function fetchConnectUrl(): Promise<string> {
  const response = await fetch(`${API_BASE}/api/me`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
  });

  if (response.status === 401) {
    const data = await response.json();
    if (data.signin_url) {
      const connectUrl = new URL(data.signin_url);
      connectUrl.searchParams.set("launch", "true");
      return connectUrl.toString();
    }
  }

  throw new Error("Failed to fetch connect URL");
}

export async function disconnectUser(): Promise<void> {
  const response = await fetch(`${API_BASE}/api/signout`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
  });

  if (!response.ok) {
    throw new Error("Failed to disconnect user");
  }
}

export async function getChats(): Promise<ChatsResponse> {
  const response = await fetch(`${API_BASE}/api/v1/chats`);
  const data = await response.json();
  return new ChatsResponse(data);
}

export async function getChat(chatId: string): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE}/api/v1/chat/${chatId}`);
  const data = await response.json();
  return new ChatResponse(data);
}

export async function getModels(query?: string): Promise<Model[]> {
  try {
    const { models: modelsResponse } = await ollama.list();

    let models: Model[] = modelsResponse
      .filter((m: ModelResponse) => {
        const families = m.details?.families;

        if (!families || families.length === 0) {
          return true;
        }

        const isBertOnly = families.every((family: string) =>
          family.toLowerCase().includes("bert"),
        );

        return !isBertOnly;
      })
      .map((m: ModelResponse) => {
        // Remove the latest tag from the returned model
        const modelName = m.name.replace(/:latest$/, "");

        return new Model({
          model: modelName,
          digest: m.digest,
          modified_at: m.modified_at ? new Date(m.modified_at) : undefined,
        });
      });

    // Filter by query if provided
    if (query) {
      const normalizedQuery = query.toLowerCase().trim();

      const filteredModels = models.filter((m: Model) => {
        return m.model.toLowerCase().startsWith(normalizedQuery);
      });

      let exactMatch = false;
      for (const m of filteredModels) {
        if (m.model.toLowerCase() === normalizedQuery) {
          exactMatch = true;
          break;
        }
      }

      // Add query if it's in the registry and not already in the list
      if (!exactMatch) {
        const result = await getModelUpstreamInfo(new Model({ model: query }));
        const existsUpstream = result.exists;
        if (existsUpstream) {
          filteredModels.push(new Model({ model: query }));
        }
      }

      models = filteredModels;
    }

    return models;
  } catch (err) {
    throw new Error(`Failed to fetch models: ${err}`);
  }
}

export async function getClaudeDesktopAvailableModels(
  includeCloudModels = false,
): Promise<Model[]> {
  try {
    const [localResult, cloudResult] = await Promise.all([
      ollama.list(),
      includeCloudModels
        ? fetch(`${API_BASE}/api/v1/models/cloud`)
            .then(async (response) => {
              if (!response.ok) {
                throw new Error(`cloud model list returned ${response.status}`);
              }
              return (await response.json()) as { models?: ModelResponse[] };
            })
            .catch((error) => {
              console.warn("Failed to fetch cloud models:", error);
              return { models: [] };
            })
        : Promise.resolve({ models: [] as ModelResponse[] }),
    ]);

    const localModels = localResult.models.filter((model: ModelResponse) => {
      const response = model as ModelResponse & {
        remote_model?: string;
        remote_host?: string;
      };
      const name = model.name.replace(/:latest$/, "");
      return (
        !response.remote_model &&
        !response.remote_host &&
        !name.endsWith("cloud")
      );
    });
    const cloudModels = (cloudResult.models ?? []).map((model) => {
      const name = model.name.replace(/:latest$/, "");
      const tag = name.slice(name.lastIndexOf(":") + 1).toLowerCase();
      const explicitCloud =
        name.endsWith(":cloud") ||
        (name.includes(":") && tag.endsWith("-cloud"));
      return {
        ...model,
        name: explicitCloud ? name : `${name}:cloud`,
      };
    });

    const seen = new Set<string>();
    return [...localModels, ...cloudModels]
      .filter((model: ModelResponse) => {
        const base = model.name
          .replace(/:latest$/, "")
          .replace(/:cloud$/, "");
        if (!base || seen.has(base)) return false;

        const families = model.details?.families;
        const supported =
          !families ||
          families.length === 0 ||
          !families.every((family: string) =>
            family.toLowerCase().includes("bert"),
          );
        if (supported) seen.add(base);
        return supported;
      })
      .map(
        (model: ModelResponse) =>
          new Model({
            model: model.name.replace(/:latest$/, ""),
            digest: model.digest,
            modified_at: model.modified_at
              ? new Date(model.modified_at)
              : undefined,
          }),
      );
  } catch (err) {
    throw new Error(`Failed to fetch Ollama models: ${err}`);
  }
}

export type ReasoningValue = string | boolean;
export interface ModelPreferences {
  contextLength?: number;
  historyLimit?: number;
  think?: ReasoningValue;
}

export async function modelPreferences(
  model: string,
  update?: ModelPreferences,
): Promise<ModelPreferences> {
  const params = new URLSearchParams({ model });
  const response = await fetch(
    `${API_BASE}/api/v1/models/preferences?${params}`,
    {
      cache: "no-store",
      ...(update && {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(update),
      }),
    },
  );
  if (!response.ok)
    throw new Error(
      update
        ? "Couldn’t save settings for this model."
        : "Couldn’t load settings for this model.",
    );
  return response.json();
}

export interface ReasoningOptions {
  values: ReasoningValue[];
  default: ReasoningValue;
}
export interface ModelDetails extends ModelCapabilitiesResponse {
  voices?: string[];
  thinking?: ReasoningOptions;
  contextLimit?: number;
  maximum?: number;
  architecture?: string;
  remote?: boolean;
}

export type RunningModel = {
  name: string;
  size: number;
  context_length: number;
};

export async function getRunningModels(
  signal: AbortSignal,
): Promise<RunningModel[]> {
  const response = await fetch(`${API_BASE}/api/ps`, { signal });
  if (!response.ok) throw new Error("Cannot check model memory");
  const { models } = await response.json();
  return Array.isArray(models) ? models : [];
}

export async function getModelCapabilities(
  modelName: string,
): Promise<ModelDetails> {
  try {
    const details = (await ollama.show({ model: modelName })) as unknown as {
      model_info?: Record<string, unknown>;
      capabilities?: string[];
      thinking?: ReasoningOptions;
      voices?: string[];
      serving_context_length?: number;
      remote_host?: string;
      remote_model?: string;
    };
    const info = details.model_info;
    const architecture = String(info?.["general.architecture"] || "");
    return Object.assign(
      new ModelCapabilitiesResponse({
        capabilities: Array.isArray(details.capabilities)
          ? details.capabilities
          : [],
      }),
      {
        architecture,
        thinking: details.thinking,
        voices: Array.isArray(details.voices) ? details.voices : [],
        contextLimit: details.serving_context_length,
        maximum: Number(info?.[architecture + ".context_length"]) || undefined,
        remote: !!(details.remote_host || details.remote_model),
      },
    );
  } catch (error) {
    // Model might not be downloaded yet, return empty capabilities
    console.error(`Failed to get capabilities for ${modelName}:`, error);
    return new ModelCapabilitiesResponse({ capabilities: [] });
  }
}

export interface EditReview {
  id: string;
  path: string;
  before: string;
  after: string;
  create: boolean;
}
export interface SkillSummary {
  name: string;
  description: string;
  bytes: number;
}
export async function listSkills(signal: AbortSignal): Promise<SkillSummary[]> {
  const response = await fetch(`${API_BASE}/api/v1/skills`, { signal });
  if (!response.ok) throw new Error("Unable to read skills");
  const items = await response.json();
  return Array.isArray(items) ? items : [];
}

export interface ProjectPreview {
  name: string;
  entries?: string[];
  truncated?: boolean;
}
export interface ProjectAccess extends ProjectPreview {
  id: string;
  sharedModel?: string;
  allowEdits: boolean;
}
export type ChatEventUnion = ChatEvent | DownloadEvent | ErrorEvent;

export async function* sendMessage(
  chatId: string,
  message: string,
  model: Model,
  attachments?: Array<{ filename: string; data: Uint8Array }>,
  signal?: AbortSignal,
  index?: number,
  webSearch?: boolean,
  fileTools?: boolean,
  forceUpdate?: boolean,
  think?: boolean | string,
): AsyncGenerator<ChatEventUnion> {
  // Convert Uint8Array to base64 for JSON serialization
  const serializedAttachments = attachments?.map((att) => ({
    filename: att.filename,
    data: uint8ArrayToBase64(att.data),
  }));

  // Send think parameter when it's explicitly set (true, false, or a non-empty string).
  const shouldSendThink =
    think !== undefined &&
    (typeof think === "boolean" || (typeof think === "string" && think !== ""));

  const response = await fetch(`${API_BASE}/api/v1/chat/${chatId}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(
      new ChatRequest({
        model: model.model,
        prompt: message,
        ...(index !== undefined ? { index } : {}),
        ...(serializedAttachments !== undefined
          ? { attachments: serializedAttachments }
          : {}),
        // Always send web_search as a boolean value (default to false)
        web_search: webSearch ?? false,
        file_tools: fileTools ?? false,
        ...(forceUpdate !== undefined ? { forceUpdate } : {}),
        ...(shouldSendThink ? { think } : {}),
      }),
    ),
    signal,
  });

  const events = parseJsonlFromResponse<
    ChatEventUnion | { eventName?: undefined; error?: unknown }
  >(response);
  let terminalEventReceived = false;
  try {
    for await (const event of events) {
      if (!event.eventName && typeof event.error === "string") {
        if (terminalEventReceived) continue;
        terminalEventReceived = true;
        yield new ErrorEvent({ eventName: "error", error: event.error });
        continue;
      }

      terminalEventReceived ||=
        event.eventName === "done" || event.eventName === "error";
      switch (event.eventName) {
        case "download":
          yield new DownloadEvent(event);
          break;
        case "error":
          yield new ErrorEvent(event);
          break;
        default:
          yield new ChatEvent(event);
          break;
      }
    }
  } catch (error) {
    if (terminalEventReceived || signal?.aborted) return;
    console.error("chat stream failed", error);
  }

  if (!terminalEventReceived && !signal?.aborted) {
    yield new ErrorEvent({
      eventName: "error",
      error: "The request was interrupted.",
    });
  }
}

export async function getSettings(): Promise<{
  settings: Settings;
}> {
  const response = await fetch(`${API_BASE}/api/v1/settings`);
  if (!response.ok) {
    throw new Error("Failed to fetch settings");
  }
  const data = await response.json();
  return {
    settings: new Settings(data.settings),
  };
}

export async function updateSettings(settings: Settings): Promise<{
  settings: Settings;
}> {
  const response = await fetch(`${API_BASE}/api/v1/settings`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(settings),
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(error || "Failed to update settings");
  }
  const data = await response.json();
  return {
    settings: new Settings(data.settings),
  };
}

export async function updateCloudSetting(
  enabled: boolean,
): Promise<CloudStatusResponse> {
  const response = await fetch(`${API_BASE}/api/v1/cloud`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ enabled }),
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(error || "Failed to update cloud setting");
  }

  const data = await response.json();
  return {
    disabled: Boolean(data.disabled),
    source: (data.source as CloudStatusSource) || "none",
  };
}

export async function renameChat(chatId: string, title: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/chat/${chatId}/rename`, {
    method: "PUT",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ title: title.trim() }),
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(error || "Failed to rename chat");
  }
}

export async function deleteChat(chatId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/chat/${chatId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(error || "Failed to delete chat");
  }
}

// Get upstream information for model staleness checking
export async function getModelUpstreamInfo(
  model: Model,
): Promise<{ stale: boolean; exists: boolean; error?: string }> {
  try {
    const response = await fetch(`${API_BASE}/api/v1/model/upstream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: model.model,
      }),
    });

    if (!response.ok) {
      console.warn(
        `Failed to check upstream for ${model.model}: ${response.status}`,
      );
      return { stale: false, exists: false };
    }

    const data = await response.json();

    if (data.error) {
      console.warn(`Upstream check: ${data.error}`);
      return { stale: false, exists: false, error: data.error };
    }

    return { stale: !!data.stale, exists: true };
  } catch (error) {
    console.warn(`Error checking model staleness:`, error);
    return { stale: false, exists: false };
  }
}

export async function* pullModel(
  modelName: string,
  signal?: AbortSignal,
): AsyncGenerator<{
  status: string;
  digest?: string;
  total?: number;
  completed?: number;
  done?: boolean;
}> {
  const response = await fetch(`${API_BASE}/api/v1/models/pull`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ name: modelName }),
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to pull model: ${response.statusText}`);
  }

  for await (const event of parseJsonlFromResponse<{
    status: string;
    digest?: string;
    total?: number;
    completed?: number;
    done?: boolean;
  }>(response)) {
    yield event;
  }
}

export interface ModelRecommendation {
  model: string;
  description: string;
  thinking?: ReasoningOptions;
  context_length?: number;
  max_output_tokens?: number;
  vram_bytes?: number;
}

export interface ModelRecommendationsResponse {
  recommendations: ModelRecommendation[];
}

export async function getModelRecommendations(): Promise<
  ModelRecommendation[]
> {
  const response = await fetch(
    `${API_BASE}/api/experimental/model-recommendations`,
  );
  if (!response.ok) {
    throw new Error(
      `Failed to fetch model recommendations: ${response.statusText}`,
    );
  }
  const data: ModelRecommendationsResponse = await response.json();
  return data.recommendations || [];
}

export async function getInferenceCompute(): Promise<InferenceComputeResponse> {
  const response = await fetch(`${API_BASE}/api/v1/inference-compute`);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch inference compute: ${response.statusText}`,
    );
  }

  const data = await response.json();
  return new InferenceComputeResponse(data);
}

export async function fetchHealth(): Promise<boolean> {
  try {
    // Use the /api/version endpoint as a health check
    const response = await fetch(`${API_BASE}/api/version`, {
      method: "GET",
      headers: {
        "Content-Type": "application/json",
      },
    });

    if (response.ok) {
      const data = await response.json();
      // If we get a version back, the server is healthy
      return !!data.version;
    }

    return false;
  } catch (error) {
    console.error("Error checking health:", error);
    return false;
  }
}

export async function getCloudStatus(): Promise<CloudStatusResponse | null> {
  const response = await fetch(`${API_BASE}/api/v1/cloud`);
  if (!response.ok) {
    throw new Error(`Failed to fetch cloud status: ${response.status}`);
  }

  const data = await response.json();
  return {
    disabled: Boolean(data.disabled),
    source: (data.source as CloudStatusSource) || "none",
  };
}
