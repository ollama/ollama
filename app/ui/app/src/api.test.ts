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
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it.each([
    {
      name: "partial text and no terminal event after a completed download",
      sent: [
        { eventName: "download", done: true },
        { eventName: "chat", content: "partial" },
      ],
      expected: [
        { eventName: "download", done: true },
        { eventName: "chat", content: "partial" },
        {
          eventName: "error",
          error: "The response was interrupted. Please try again.",
        },
      ],
    },
    {
      name: "completed download followed by the chat done event",
      sent: [{ eventName: "download", done: true }, { eventName: "done" }],
      expected: [{ eventName: "download", done: true }, { eventName: "done" }],
    },
    {
      name: "a backend error",
      sent: [
        {
          eventName: "error",
          error: "Please sign in",
          code: "cloud_unauthorized",
        },
      ],
      expected: [
        {
          eventName: "error",
          error: "Please sign in",
          code: "cloud_unauthorized",
        },
      ],
    },
    {
      name: "a handler error before any event",
      sent: [{ error: "chat not found" }],
      expected: [{ eventName: "error", error: "chat not found" }],
    },
    {
      name: "a handler error after partial text",
      sent: [
        { eventName: "chat", content: "partial" },
        { error: "failed to save message" },
      ],
      expected: [
        { eventName: "chat", content: "partial" },
        { eventName: "error", error: "failed to save message" },
      ],
    },
    {
      name: "a handler error after an error event",
      sent: [
        { eventName: "error", error: "Unable to download model" },
        { error: "failed to download model: offline" },
      ],
      expected: [{ eventName: "error", error: "Unable to download model" }],
    },
  ])("handles $name", async ({ sent, expected }) => {
    const body = sent.map((event) => JSON.stringify(event)).join("\n");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));

    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
    )) {
      events.push(event);
    }
    expect(events).toMatchObject(expected);
  });

  it("does not report an interruption on cancellation", async () => {
    const body = [
      { eventName: "chat", content: "partial" },
      { eventName: "chat", content: "buffered" },
    ]
      .map((event) => JSON.stringify(event))
      .join("\n");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const controller = new AbortController();

    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
      undefined,
      controller.signal,
    )) {
      events.push(event.eventName);
      controller.abort();
    }
    expect(events).toEqual(["chat", "chat"]);
  });

  // failingBody streams the events, then fails the next read with error().
  function failingBody(events: object[], error: () => Error) {
    const encoder = new TextEncoder();
    let sent = false;
    return new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent) {
          controller.error(error());
          return;
        }
        sent = true;
        for (const event of events) {
          controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
        }
      },
    });
  }

  it("reports an interruption when the connection resets", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const body = failingBody(
      [{ eventName: "chat", content: "partial" }],
      () => new TypeError("network error"),
    );
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));

    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
    )) {
      events.push(event);
    }
    expect(events).toMatchObject([
      { eventName: "chat", content: "partial" },
      {
        eventName: "error",
        error: "The response was interrupted. Please try again.",
      },
    ]);
  });

  it("ends quietly when cancellation aborts the read", async () => {
    const controller = new AbortController();
    const body = failingBody(
      [{ eventName: "chat", content: "partial" }],
      () => new DOMException("The operation was aborted.", "AbortError"),
    );
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));

    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
      undefined,
      controller.signal,
    )) {
      events.push(event.eventName);
      controller.abort();
    }
    expect(events).toEqual(["chat"]);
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

  it("returns installed local models while pruning remote entries", async () => {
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
