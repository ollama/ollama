import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, create } from "react-test-renderer";
import { afterEach, expect, it, vi } from "vitest";
import { useModelPreferences, type ModelSettings } from "./useModelPreferences";
import type { ModelPreferences } from "@/api";

afterEach(() => vi.unstubAllGlobals());

async function renderModel(model: string) {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const client = new QueryClient();
  let current!: ModelSettings;
  let renderer!: ReturnType<typeof create>;
  function Probe({ name }: { name: string }) {
    current = useModelPreferences(name);
    return null;
  }

  async function select(name: string) {
    const element = (
      <QueryClientProvider client={client}>
        <Probe name={name} />
      </QueryClientProvider>
    );
    await act(async () => {
      if (renderer) renderer.update(element);
      else renderer = create(element);
    });
    await check(() => expect(current.ready).toBe(true));
  }
  async function check(test: () => void) {
    await vi.waitFor(
      async () => {
        await act(async () => {
          await new Promise((resolve) => setTimeout(resolve, 0));
        });
        test();
      },
      { interval: 5 },
    );
  }
  await select(model);
  return {
    get value() {
      return current;
    },
    select,
    check,
    async close() {
      await act(async () => renderer.unmount());
      client.clear();
    },
  };
}

it("serializes rapid changes and isolates pending preferences across model switches", async () => {
  let finish!: () => void;
  const first = new Promise<void>((done) => {
    finish = done;
  });
  const writes: [string, ModelPreferences][] = [];
  vi.stubGlobal("fetch", async (input: string, init: RequestInit) => {
    const model = new URL(input).searchParams.get("model")!;
    if (init.method !== "PUT") return Response.json({});
    const values = JSON.parse(String(init.body));
    writes.push([model, values]);
    if (writes.length === 1) await first;
    return Response.json(values);
  });
  const control = await renderModel("sample:latest");
  try {
    await act(async () => {
      control.value.update({ contextLength: 8192 });
      control.value.update({ think: false });
    });
    await control.check(() =>
      expect(control.value.values).toEqual({
        contextLength: 8192,
        think: false,
      }),
    );
    expect(writes).toEqual([["sample", { contextLength: 8192 }]]);
    await control.select("gemma4:31b-cloud");
    expect(control.value.values).toEqual({});
    expect(control.value.saving).toBe(false);
    await act(async () =>
      control.value.update({ historyLimit: 16384, think: true }),
    );
    await control.check(() => expect(control.value.saving).toBe(false));
    await act(async () => finish());
    await control.check(() => expect(writes).toHaveLength(3));
    expect(writes[1]).toEqual([
      "gemma4:31b:cloud",
      { historyLimit: 16384, think: true },
    ]);
    expect(writes[2]).toEqual([
      "sample",
      { contextLength: 8192, think: false },
    ]);
    await control.select("gemma4:31b:cloud");
    expect(control.value.values).toEqual({ historyLimit: 16384, think: true });
    await control.select("library/sample");
    expect(control.value.values).toEqual({ contextLength: 8192, think: false });
    await act(async () => control.value.update({ contextLength: undefined }));
    await control.check(() =>
      expect(writes.at(-1)).toEqual(["sample", { think: false }]),
    );
  } finally {
    await control.close();
  }
});

it("rolls a rejected change back and retries only that setting", async () => {
  const calls = vi
    .fn()
    .mockResolvedValueOnce(
      Response.json({ contextLength: 4096, think: "medium" }),
    )
    .mockResolvedValueOnce(new Response("", { status: 500 }))
    .mockResolvedValueOnce(
      Response.json({ contextLength: 4096, think: "high" }),
    );
  vi.stubGlobal("fetch", calls);
  const control = await renderModel("gpt-oss:20b");
  try {
    await act(async () => control.value.update({ think: "high" }));
    await control.check(() => {
      expect(control.value.error?.message).toContain("save settings");
      expect(control.value.values.think).toBe("medium");
    });
    await act(async () => control.value.retry());
    await control.check(() => {
      expect(control.value.error).toBeNull();
      expect(control.value.values.think).toBe("high");
    });
    expect(JSON.parse(calls.mock.calls[2][1].body)).toEqual({
      contextLength: 4096,
      think: "high",
    });
  } finally {
    await control.close();
  }
});
