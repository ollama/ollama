import { describe, it, expect, vi, afterEach } from "vitest";
import {
  initialFilters,
  matchesDownloadSize,
  searchParams,
  installedKey,
  publicName,
  libraryURL,
  layerPercentage,
  downloadStatus,
  pullModel,
  manageModel,
} from "./modelLibrary";
import { ModelTransfers } from "./modelTransfers";

afterEach(() => vi.unstubAllGlobals());
describe("model directory", () => {
  it("preserves query filters across pages", () => {
    const query = new URLSearchParams(
      searchParams(
        {
          ...initialFilters,
          q: " A&B ",
          source: "local",
          size: "8",
          feature: "tools",
          sort: "name",
        },
        2,
      ),
    );
    expect(query.get("q")).toBe("A&B");
    expect(query.getAll("c")).toEqual(["local", "tools"]);
    expect(query.get("page")).toBe("2");
    expect(query.get("o")).toBe("name");
    expect(query.get("s")).toBe("8");
    expect(searchParams(initialFilters)).toBe("");
  });
  it.each([
    ["9.5GB", "8", false],
    ["6.6GB - 9.5GB", "8", false],
    ["4.6GB – 7.5GB", "8", true],
    ["385 MB", "8", true],
    ["64GB", "64", true],
    ["64GB", "over64", false],
    ["0.2TB", "over64", true],
    ["Unknown", "8", false],
    ["Unknown", "", true],
  ] as const)(
    "checks the download size for %s with %s",
    (size, limit, expected) => {
      expect(
        matchesDownloadSize({ name: "local", size, cloud: false }, limit),
      ).toBe(expected);
    },
  );
  it("hides usage-only tags while a local size filter is active", () => {
    const cloud = { name: "remote:cloud", cloud: true, size: "Low usage" };
    expect(matchesDownloadSize(cloud, "8")).toBe(false);
    expect(matchesDownloadSize(cloud, "")).toBe(true);
  });
  it("normalizes explicit latest and keeps community namespaces", () => {
    expect(installedKey("library/Gemma4:latest")).toBe("gemma4");
    expect(installedKey("author/Gemma4:latest")).toBe("author/gemma4");
    expect(publicName("author/gemma4:e2b")).toBe(true);
    expect(publicName("registry.invalid/author/tag")).toBe(false);
    expect(libraryURL("gemma4:31b-cloud")).toMatch(/\/library\/gemma4$/);
    expect(libraryURL("community/small")).toMatch(/\/community\/small$/);
  });
  it("never converts a non-byte phase into a percentage", () => {
    expect(layerPercentage({ status: "verifying" })).toBeUndefined();
    expect(
      layerPercentage({ status: "pulling", total: 100, completed: 18 }),
    ).toBe(18);
    expect(
      layerPercentage({ status: "pulling", total: 100, completed: 130 }),
    ).toBe(100);
  });
  it("distinguishes small supporting files from weight transfers", () => {
    expect(downloadStatus({ status: "pulling config", total: 10831 })).toBe(
      "Downloading supporting files…",
    );
    expect(downloadStatus({ status: "pulling weights", total: 46000000 })).toBe(
      "Downloading layer",
    );
  });
  it("streams layer progress and passes the digest back for management", async () => {
    const mock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          '{"status":"pulling","total":10,"completed":5}\n{"status":"success"}',
        ),
      )
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", mock);
    const events = [];
    for await (const event of pullModel("sample", undefined, "old"))
      events.push(event.status);
    expect(events).toEqual(["pulling", "success"]);
    await manageModel("remove", "sample", "old");
    expect(mock.mock.calls[1][1].method).toBe("DELETE");
    for (const [, opts] of mock.mock.calls)
      expect(JSON.parse(opts.body)).toEqual({ model: "sample", digest: "old" });
  });
  it.each([
    ['{"status":"pulling"}', "interrupted"],
    ['{"error":"disk full"}', "disk full"],
  ])("rejects incomplete pulls %s", async (body, reason) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    await expect(
      (async () => {
        for await (const event of pullModel("test")) void event;
      })(),
    ).rejects.toThrow(reason);
  });
  it("serializes operations, drops duplicate tags, and resumes after a pause", async () => {
    const requests: string[] = [];
    const releases = new Map<string, () => void>();
    const pull = async function* (name: string, signal?: AbortSignal) {
      requests.push(name);
      const pending = new Promise<void>((resolve) => {
        releases.set(name, resolve);
        signal?.addEventListener("abort", () => resolve(), { once: true });
      });
      yield { status: "pulling", completed: 15, total: 100 };
      await pending;
      if (signal?.aborted) throw new Error("cancelled");
      yield { status: "success" };
    };
    const changed = vi.fn();
    const queue = new ModelTransfers(changed, pull);
    queue.add("qwen3");
    queue.add("QWEN3:latest");
    queue.add("second");
    queue.add("third");
    queue.dismiss("third");
    expect(requests).toEqual(["qwen3"]);
    expect(queue.count()).toBe(2);
    queue.pause("qwen3");
    await vi.waitFor(() => expect(requests).toEqual(["qwen3", "second"]));
    expect(queue.snapshot()[0].state).toBe("paused");
    queue.add("qwen3");
    releases.get("second")!();
    await vi.waitFor(() =>
      expect(requests).toEqual(["qwen3", "second", "qwen3"]),
    );
    releases.get("qwen3")!();
    await vi.waitFor(() => expect(queue.count()).toBe(0));
    expect(changed).toHaveBeenCalledTimes(3);
    expect(queue.snapshot().every((t) => t.state === "done")).toBe(true);
  });
  it("can resume immediately while the previous connection is closing", async () => {
    let attempts = 0;
    const pull = async function* (name: string, signal?: AbortSignal) {
      attempts++;
      if (attempts === 1) {
        await new Promise((resolve) =>
          signal?.addEventListener("abort", resolve, { once: true }),
        );
        throw new Error("aborted " + name);
      }
      yield { status: "success" };
    };
    const queue = new ModelTransfers(vi.fn(), pull);
    queue.add("a");
    queue.pause("a");
    queue.add("a");
    await vi.waitFor(() => expect(queue.snapshot()[0].state).toBe("done"));
    expect(attempts).toBe(2);
  });
});
