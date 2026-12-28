import { afterEach, describe, expect, it, vi } from "vitest";
const { listModels } = vi.hoisted(() => ({ listModels: vi.fn() }));
vi.mock("./lib/ollama-client", () => ({
  ollamaClient: { list: listModels },
}));

import {
  attachmentURL,
  getChat,
  fetchConnectUrl,
  getCloudCatalog,
  getCloudBalance,
  getClaudeDesktopAvailableModels,
  getClaudeDesktopModelsSettings,
  getCodexDesktopModelsSettings,
  getIntegrationStatuses,
  sendMessage,
} from "./api";
import { Model } from "@/gotypes";

describe("Ollama Cloud", () => {
  afterEach(() => vi.unstubAllGlobals());
  it("uses the tagged cloud name without changing an explicit source", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        Response.json({
          models: [
            {
              name: "gemma4:31b",
              capabilities: ["completion", "vision", "tools"],
            },
            { name: "tagless" },
            { name: "gemma4:12b:cloud" },
          ],
        }),
      ),
    );
    const models = await getCloudCatalog();
    expect(models.map((m) => m.model)).toEqual([
      "gemma4:31b-cloud",
      "tagless:cloud",
      "gemma4:12b:cloud",
    ]);
    expect(models.every((m) => m.isCloud())).toBe(true);
    expect(models[0].capabilities).toContain("vision");
  });
  it.each([
    [0, 0],
    [4.5, 4.5],
    [undefined, null],
    ["0", null],
  ])(
    "distinguishes included balance %s from purchased credits",
    async (amount, expected) => {
      vi.stubGlobal(
        "fetch",
        vi.fn().mockResolvedValue(
          Response.json({
            included: { balance_usd: amount },
            purchased: { balance_usd: 10 },
          }),
        ),
      );
      expect(
        (await getCloudBalance(new AbortController().signal)).included,
      ).toBe(expected);
    },
  );
});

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

  it("fetches metadata and keeps the selected attachment ID when editing", async () => {
    const file = { filename: "same.txt", id: 8, size: 2048 };
    const data = {
      chat: { id: "c", messages: [{ role: "user", attachments: [file] }] },
    };
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(Response.json(data))
      .mockResolvedValueOnce(Response.json(data))
      .mockResolvedValueOnce(new Response(JSON.stringify(done) + "\n"));
    vi.stubGlobal("fetch", fetch);
    const result = await getChat("c");
    expect(fetch.mock.calls[0][0]).toMatch(/\/chat\/c\?attachments=metadata$/);
    expect(result.chat.messages[0].attachments?.[0]).toMatchObject(file);
    await getChat("c", true);
    expect(fetch.mock.calls[1][0]).toMatch(/\/chat\/c$/);
    expect(attachmentURL("a/b", 8)).toMatch(/\/chat\/a%2Fb\/media\/8$/);
    expect(attachmentURL("new", 8)).toBeUndefined();
    expect(attachmentURL("c", -1)).toBeUndefined();
    const events = [];
    for await (const event of sendMessage(
      "c",
      "edited",
      new Model({ model: "test" }),
      [{ ...file, data: new Uint8Array() }],
      undefined,
      0,
    ))
      events.push(event);
    expect(events).toHaveLength(1);
    expect(JSON.parse(fetch.mock.calls[2][1].body).attachments).toEqual([
      { id: 8, filename: file.filename, data: "" },
    ]);
  });

  it("sends a cloud grant for the requested turn without copying the path or preview to the API", async () => {
    const fetch = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify(done) + "\n"));
    vi.stubGlobal("fetch", fetch);
    const project = {
      id: "native-id",
      name: "folder",
      entries: ["private.txt"],
      allowEdits: true,
    };
    const events = [];
    for await (const event of sendMessage(
      "abc",
      "question",
      new Model({ model: "example:cloud" }),
      undefined,
      undefined,
      undefined,
      false,
      project,
      false,
      false,
      "review",
      true,
    ))
      events.push(event);
    expect(events).toHaveLength(1);
    const body = JSON.parse(fetch.mock.calls[0][1].body);
    expect(body).toMatchObject({
      model: "example:cloud",
      file_tools: true,
      projectId: "native-id",
      shareContext: true,
      skill: "review",
      allowEdits: true,
      think: false,
    });
    expect(JSON.stringify(body)).not.toContain("private.txt");
  });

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

  it("reports a failure to open the stream and ignores an intentional stop", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("disconnected")),
    );
    const controller = new AbortController();
    const collect = async () => {
      const events = [];
      for await (const event of sendMessage(
        "new",
        "example",
        new Model({ model: "test" }),
        undefined,
        controller.signal,
      ))
        events.push(event);
      return events;
    };
    expect(await collect()).toMatchObject([interruption]);
    controller.abort();
    expect(await collect()).toHaveLength(0);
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

  it("rejects malformed integration metadata before Apps renders", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}")));
    await expect(getIntegrationStatuses()).rejects.toThrow(
      "Invalid integration list",
    );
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
