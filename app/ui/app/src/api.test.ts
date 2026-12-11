import { afterEach, describe, expect, it, vi } from "vitest";
const { listModels } = vi.hoisted(() => ({ listModels: vi.fn() }));
vi.mock("./lib/ollama-client", () => ({
  ollamaClient: { list: listModels },
}));

import {
  fetchConnectUrl,
  getClaudeDesktopAvailableModels,
  getClaudeDesktopModelsSettings,
  getCodexDesktopModelsSettings,
  getIntegrationStatuses,
  sendMessage,
} from "./api";
import { Model } from "@/gotypes";

describe("sendMessage", () => {
  const partial = { eventName: "chat", content: "partial" };
  const downloadDone = { eventName: "download", done: true };
  const done = { eventName: "done" };
  const backendError = {
    eventName: "error",
    error: "Please sign in",
    code: "cloud_unauthorized",
  };
  const interruption = {
    eventName: "error",
    error: "The request was interrupted.",
  };

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function collectEvents(body: BodyInit, controller?: AbortController) {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
      undefined,
      controller?.signal,
    )) {
      events.push(event);
      controller?.abort();
    }
    return events;
  }

  it.each([
    {
      name: "partial text and no terminal event after a completed download",
      sent: [downloadDone, partial],
      expected: [downloadDone, partial, interruption],
    },
    {
      name: "completed download followed by the chat done event",
      sent: [downloadDone, done],
      expected: [downloadDone, done],
    },
    {
      name: "a handler error after partial text",
      sent: [partial, { error: "failed to save message" }],
      expected: [
        partial,
        { eventName: "error", error: "failed to save message" },
      ],
    },
    {
      name: "a coded backend error followed by a bare handler error",
      sent: [backendError, { error: "failed to fetch model" }],
      expected: [backendError],
    },
  ])("handles $name", async ({ sent, expected }) => {
    const body = sent.map((event) => JSON.stringify(event)).join("\n");
    expect(await collectEvents(body)).toMatchObject(expected);
  });

  it("reports an interruption when the connection resets", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let sent = false;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent) {
          controller.error(new TypeError("network error"));
          return;
        }
        sent = true;
        controller.enqueue(
          new TextEncoder().encode(JSON.stringify(partial) + "\n"),
        );
      },
    });
    expect(await collectEvents(body)).toMatchObject([partial, interruption]);
  });

  it("ends quietly when a cancelled stream closes", async () => {
    const body = JSON.stringify(partial) + "\n";
    const events = await collectEvents(body, new AbortController());
    expect(events).toMatchObject([partial]);
  });
});

describe("desktop model settings", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("requests summaries and catalogs through the configured API server", async () => {
    const response = { settings: { selected: ["saved-model"] } };
    const fetch = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify(response)));
    vi.stubGlobal("fetch", fetch);
    await expect(getCodexDesktopModelsSettings(false)).resolves.toEqual(
      response,
    );
    expect(fetch).toHaveBeenLastCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations/chatgpt/models?catalog=false",
      { signal: undefined },
    );
    fetch.mockResolvedValue(new Response(JSON.stringify({ installed: true })));
    const controller = new AbortController();
    await expect(
      getClaudeDesktopModelsSettings(true, controller.signal),
    ).resolves.toEqual({ installed: true });
    expect(fetch).toHaveBeenLastCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations/claude-desktop/models?catalog=true",
      { signal: controller.signal },
    );
  });

  it("rejects failed discovery responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("timed out", { status: 504 })),
    );
    await expect(getCodexDesktopModelsSettings(true)).rejects.toThrow("504");
  });
});

describe("fetchConnectUrl", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("requests a desktop handoff after account creation", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            signin_url:
              "https://ollama.com/connect?name=MacBook&key=public-key",
          }),
          { status: 401 },
        ),
      ),
    );

    await expect(fetchConnectUrl()).resolves.toBe(
      "https://ollama.com/connect?name=MacBook&key=public-key&launch=true",
    );
  });
});

describe("getIntegrationStatuses", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns desktop and launcher integration metadata", async () => {
    const fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify([
          {
            id: "claude-desktop",
            name: "Claude",
            description: "Use Ollama models in Claude Desktop",
            installed: true,
          },
          {
            id: "opencode",
            name: "OpenCode",
            description: "Open-source coding agent",
            command: "ollama launch opencode",
          },
        ]),
        { status: 200 },
      ),
    );
    vi.stubGlobal("fetch", fetch);

    await expect(getIntegrationStatuses()).resolves.toEqual([
      {
        id: "claude-desktop",
        name: "Claude",
        description: "Use Ollama models in Claude Desktop",
        installed: true,
      },
      {
        id: "opencode",
        name: "OpenCode",
        description: "Open-source coding agent",
        command: "ollama launch opencode",
      },
    ]);
    expect(fetch).toHaveBeenCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations",
    );
  });
});

describe("getClaudeDesktopAvailableModels", () => {
  afterEach(() => {
    listModels.mockReset();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns installed local models while pruning cloud placeholders", async () => {
    listModels.mockResolvedValue({
      models: [
        { name: "llama3.2:latest", digest: "local" },
        {
          name: "remote-placeholder",
          digest: "remote",
          remote_host: "https://ollama.com",
        },
      ],
    });
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels();

    expect(models.map((model) => model.model)).toEqual(["llama3.2"]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("includes self-hosted routes alongside local and account cloud models", async () => {
    listModels.mockResolvedValue({
      models: [
        { name: "local-model:latest", digest: "local" },
        {
          name: "remote-alias:latest",
          digest: "remote",
          remote_host: "http://inference.example:11434",
          remote_model: "upstream-model:8b",
        },
        {
          name: "hosted-model:cloud",
          digest: "cloud-placeholder",
          remote_host: "https://ollama.com",
          remote_model: "hosted-model",
        },
      ],
    });
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify({ models: [{ name: "hosted-model" }] })),
        ),
    );

    const models = await getClaudeDesktopAvailableModels(true);

    expect(models.map((model) => model.model)).toEqual([
      "local-model",
      "remote-alias",
      "hosted-model:cloud",
    ]);
  });

  it.each([
    ["http://inference.example:11434", "model:8b"],
    ["https://inference.example/ollama", "model:8b"],
  ])(
    "includes self-hosted routes at %s without cloud discovery",
    async (host, upstream) => {
      listModels.mockResolvedValue({
        models: [
          { name: "remote:latest", remote_host: host, remote_model: upstream },
        ],
      });
      const fetch = vi.fn();
      vi.stubGlobal("fetch", fetch);

      const models = await getClaudeDesktopAvailableModels();

      expect(models.map((model) => model.model)).toEqual(["remote"]);
      expect(fetch).not.toHaveBeenCalled();
    },
  );

  it.each([
    { remote_model: "model:8b" },
    { remote_host: "http://inference.example:11434" },
    { remote_host: "://invalid", remote_model: "model:8b" },
    { remote_host: "inference.example", remote_model: "model:8b" },
    { remote_host: "ftp://inference.example", remote_model: "model:8b" },
    {
      remote_host: "http://inference.example:11434",
      remote_model: "model:cloud",
    },
    {
      remote_host: "http://inference.example:11434",
      remote_model: "model:8b-cloud",
    },
    {
      name: "model:cloud",
      remote_host: "http://inference.example:11434",
      remote_model: "model:8b",
    },
    {
      model: "model:8b-cloud",
      remote_host: "http://inference.example:11434",
      remote_model: "model:8b",
    },
    { remote_host: "https://ollama.com", remote_model: "model:8b" },
    { remote_host: "https://OLLAMA.COM.:443", remote_model: "model:8b" },
    { remote_host: "https://api.ollama.com", remote_model: "model:8b" },
  ])("excludes incomplete or cloud remote entries: %j", async (remote) => {
    listModels.mockResolvedValue({
      models: [{ name: "remote:latest", ...remote }],
    });
    vi.stubGlobal("fetch", vi.fn());

    expect(await getClaudeDesktopAvailableModels()).toEqual([]);
  });

  it("does not request cloud models when they are unavailable to the user", async () => {
    listModels.mockResolvedValue({
      models: [
        { name: "qwen3:8b", digest: "local" },
        { name: "deepseek-v4-flash:cloud", digest: "cached-cloud" },
        { name: "gemma4:31b-cloud", digest: "legacy-cached-cloud" },
      ],
    });
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels();

    expect(models.map((model) => model.model)).toEqual(["qwen3:8b"]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("loads the account cloud list in parallel when Cloud is available", async () => {
    listModels.mockResolvedValue({
      models: [{ name: "qwen3:8b", digest: "local" }],
    });
    const fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          models: [
            { name: "glm-5.2", digest: "cloud" },
            { name: "gemma4:31b-cloud", digest: "legacy-cloud" },
            { name: "qwen3:8b", digest: "cloud-duplicate" },
          ],
        }),
      ),
    );
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels(true);

    expect(models.map((model) => model.model)).toEqual([
      "qwen3:8b",
      "glm-5.2:cloud",
      "gemma4:31b-cloud",
    ]);
    expect(fetch).toHaveBeenCalledWith(
      "http://127.0.0.1:3001/api/v1/models/cloud",
    );
  });

  it("keeps local models when the account cloud list fails", async () => {
    listModels.mockResolvedValue({
      models: [{ name: "qwen3:8b", digest: "local" }],
    });
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));

    const models = await getClaudeDesktopAvailableModels(true);

    expect(models.map((model) => model.model)).toEqual(["qwen3:8b"]);
  });
});
