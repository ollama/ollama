import type { QueryClient } from "@tanstack/react-query";
import { installedKey, pullModel, type ModelProgress } from "./modelLibrary";

export type TransferState = "queued" | "running" | "paused" | "failed" | "done";
export interface Transfer {
  name: string;
  digest?: string;
  state: TransferState;
  progress?: ModelProgress;
  error?: string;
}

export function refreshInventory(client: QueryClient, name?: string) {
  void client.invalidateQueries({ queryKey: ["models", ""] });
  void client.invalidateQueries({ queryKey: ["runningModels"] });
  if (!name) return;
  const key = installedKey(name);
  void client.invalidateQueries({
    predicate: ({ queryKey }) =>
      (queryKey[0] === "modelCapabilities" ||
        queryKey[0] === "model-upstream") &&
      typeof queryKey[1] === "string" &&
      installedKey(queryKey[1]) === key,
  });
  client.setQueryData<Map<string, boolean>>(["staleModels"], (old) => {
    if (!old) return old;
    const updated = new Map(old);
    for (const entry of updated.keys())
      if (installedKey(entry) === key) updated.delete(entry);
    return updated;
  });
}

// Keep one pull in flight across route changes. Resuming asks Ollama to reuse
// partial layers on disk. No worker, timer or polling is needed when idle.
export class ModelTransfers {
  private entries: Transfer[] = [];
  private active?: { name: string; controller: AbortController };
  private listeners = new Set<() => void>();

  private readonly onChange: (name: string) => void;
  private readonly pull: typeof pullModel;
  constructor(onChange: (name: string) => void, pull = pullModel) {
    this.onChange = onChange;
    this.pull = pull;
  }

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  snapshot = () => this.entries;
  count = () => this.entries.filter((item) => item.state !== "done").length;

  private replace(entries: Transfer[]) {
    this.entries = entries;
    this.listeners.forEach((fn) => fn());
  }

  private update(name: string, values: Partial<Transfer>) {
    this.replace(
      this.entries.map((entry) =>
        entry.name === name ? { ...entry, ...values } : entry,
      ),
    );
  }

  add(name: string, digest?: string) {
    const key = installedKey(name);
    const previous = this.entries.find(
      (item) => installedKey(item.name) === key,
    );
    if (
      previous &&
      (previous.state === "queued" || previous.state === "running")
    )
      return;
    this.replace([
      ...this.entries.filter(
        (entry) => entry !== previous && entry.state !== "done",
      ),
      { name, digest, state: "queued" },
    ]);
    void this.next();
  }

  pause(name: string) {
    if (this.active?.name !== name) return;
    this.active.controller.abort();
    this.update(name, { state: "paused" });
  }

  dismiss(name: string) {
    if (this.active?.name === name) this.active.controller.abort();
    this.replace(this.entries.filter((entry) => entry.name !== name));
  }

  private async next() {
    if (this.active) return;
    const queued = this.entries.find((entry) => entry.state === "queued");
    if (!queued) return;
    const { name, digest } = queued;
    const controller = new AbortController();
    this.active = { name, controller };
    this.update(name, { state: "running" });
    try {
      for await (const progress of this.pull(name, controller.signal, digest)) {
        if (controller.signal.aborted) return;
        this.update(name, { progress });
      }
      if (!controller.signal.aborted) this.update(name, { state: "done" });
    } catch (error) {
      if (!controller.signal.aborted) {
        this.update(name, {
          state: "failed",
          error:
            error instanceof Error
              ? error.message
              : "Couldn’t download the model.",
        });
      }
    } finally {
      this.active = undefined;
      this.onChange(name);
      void this.next();
    }
  }
}

const queues = new WeakMap<QueryClient, ModelTransfers>();
export function transfersFor(client: QueryClient) {
  let queue = queues.get(client);
  if (!queue) {
    queue = new ModelTransfers((name) => refreshInventory(client, name));
    queues.set(client, queue);
  }
  return queue;
}
