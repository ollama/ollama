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
  const statuses = await response.json();
  if (!Array.isArray(statuses)) throw new Error("Invalid integration list");
  return statuses;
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
  if (!response.ok) throw new Error("Couldn’t load chats");
  const result = new ChatsResponse(await response.json());
  result.chatInfos?.sort(
    (a, b) =>
      b.updatedAt.getTime() - a.updatedAt.getTime() || b.id.localeCompare(a.id),
  );
  return result;
}

export type ChatAttachment = {
  id?: number;
  filename: string;
  size?: number;
  data: Uint8Array;
};

function chatURL(chatId: string) {
  return `${API_BASE}/api/v1/chat/${encodeURIComponent(chatId)}`;
}

export function attachmentURL(chatId: string, id?: number) {
  if (!id || id < 1 || !Number.isSafeInteger(id) || !chatId || chatId === "new")
    return;
  return `${chatURL(chatId)}/media/${id}`;
}

export async function getChat(
  chatId: string,
  full = false,
): Promise<ChatResponse> {
  const response = await fetch(
    chatURL(chatId) + (full ? "" : "?attachments=metadata"),
    { cache: "no-store" },
  );
  if (!response.ok) throw new Error("Couldn’t load chat.");
  const data = await response.json();
  return new ChatResponse(data);
}

type ModelTag = ModelResponse & {
  remote_host?: string;
  remote_model?: string;
  capabilities?: string[];
};

function chatModel(tag: ModelTag, cloud = false) {
  const name = tag.name.replace(/:latest$/, "");
  const model = new Model({
    model: name,
    digest: tag.digest,
    modified_at: tag.modified_at ? new Date(tag.modified_at) : undefined,
  });
  if (cloud && !model.isCloud())
    model.model +=
      name.lastIndexOf(":") > name.lastIndexOf("/") ? "-cloud" : ":cloud";
  model.remote = !!(cloud || tag.remote_host || tag.remote_model);
  model.size = tag.size;
  model.chat = supportsChat(tag);
  model.parameterSize = tag.details?.parameter_size;
  model.quantization = tag.details?.quantization_level;
  model.format = tag.details?.format;
  model.capabilities = tag.capabilities;
  return model;
}

function supportsChat(tag: ModelTag) {
  if (tag.capabilities?.length) return tag.capabilities.includes("completion");
  const families = tag.details?.families;
  return (
    !families?.length ||
    !families.every((family) => family.toLowerCase().includes("bert"))
  );
}

export async function getInstalledModels(): Promise<Model[]> {
  const { models } = await ollama.list();
  return models.map((tag) => chatModel(tag));
}

export async function getModels(): Promise<Model[]> {
  return (await getInstalledModels()).filter((model) => model.chat !== false);
}

export async function getCloudCatalog(): Promise<Model[]> {
  const response = await fetch(`${API_BASE}/api/v1/models/cloud`);
  if (!response.ok) throw new Error(`Cloud models returned ${response.status}`);
  const { models } = (await response.json()) as { models?: ModelTag[] };
  return (models ?? []).filter(supportsChat).map((tag) => chatModel(tag, true));
}

export async function getClaudeDesktopAvailableModels(
  includeCloudModels = false,
): Promise<Model[]> {
  try {
    const [local, cloud] = await Promise.all([
      getModels(),
      includeCloudModels
        ? getCloudCatalog().catch(() => [])
        : Promise.resolve([]),
    ]);
    const seen = new Set<string>();
    return [...local.filter((m) => !m.isCloud()), ...cloud].filter((m) => {
      const base = isCloudName(m.model)
        ? m.model.replace(/[:-]cloud$/i, "")
        : m.model;
      if (!base || seen.has(base)) return false;
      seen.add(base);
      return true;
    });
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
export type ChatEventUnion =
  | ChatEvent
  | DownloadEvent
  | ErrorEvent
  | { eventName: "edit_review"; edit: EditReview };

export async function* sendMessage(
  chatId: string,
  message: string,
  model: Model,
  attachments?: ChatAttachment[],
  signal?: AbortSignal,
  index?: number,
  webSearch?: boolean,
  project?: ProjectAccess,
  forceUpdate?: boolean,
  think?: boolean | string,
  skill?: string,
  shareContext?: boolean,
): AsyncGenerator<ChatEventUnion> {
  // Convert Uint8Array to base64 for JSON serialization
  const serializedAttachments = attachments?.map((att) => ({
    id: att.id,
    filename: att.filename,
    data: uint8ArrayToBase64(att.data),
  }));

  // Send think parameter when it's explicitly set (true, false, or a non-empty string).
  const shouldSendThink =
    think !== undefined &&
    (typeof think === "boolean" || (typeof think === "string" && think !== ""));

  let terminalEventReceived = false;
  try {
    const response = await fetch(chatURL(chatId), {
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
          file_tools: !!project,
          projectId: project?.id,
          skill,
          allowEdits: project?.allowEdits,
          shareContext,
          ...(forceUpdate !== undefined ? { forceUpdate } : {}),
          ...(shouldSendThink ? { think } : {}),
        }),
      ),
      signal,
    });

    const events = parseJsonlFromResponse<
      ChatEventUnion | { eventName?: undefined; error?: unknown }
    >(response);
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
        case "edit_review":
          yield event;
          break;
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

export type MessageMatches = Record<string, { index: number; excerpt: string }>;

export async function searchMessages(
  query: string,
  signal: AbortSignal,
): Promise<MessageMatches> {
  const response = await fetch(`${API_BASE}/api/v1/chats/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
    signal,
  });
  if (!response.ok) throw new Error("Couldn’t search messages");
  return response.json();
}

export async function setChatFavorite({
  id,
  favorite,
}: {
  id: string;
  favorite: boolean;
}) {
  const response = await fetch(`${API_BASE}/api/v1/chat/${id}/favorite`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ favorite }),
  });
  if (!response.ok) throw new Error("Couldn’t update favorites");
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

export { pullModel } from "./lib/modelLibrary";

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
