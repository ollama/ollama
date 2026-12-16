import { Dialog, DialogPanel, DialogTitle, Description } from "@headlessui/react";
import { useLayoutEffect, useRef, useState } from "react";
import type { Model } from "@/gotypes";

type Lifetime = "5m" | -1;
type Phase = "checking" | "choose" | "loading" | "failed";
type Pending = {
  controller: AbortController;
  ready: (send: boolean) => void;
  loading: boolean;
};

function canonical(name: string) {
  return name.replace(/:latest$/, "");
}

async function isLoaded(name: string, signal: AbortSignal) {
  const response = await fetch("/api/ps", { signal, cache: "no-store" });
  if (!response.ok) throw new Error("status");
  const { models } = await response.json();
  if (models !== null && !Array.isArray(models)) throw new Error("status");
  return (models ?? []).some((m: { name?: string; model?: string }) =>
    canonical(m.name || m.model || "") === canonical(name),
  );
}

// A pending request belongs to exactly one chat, model and draft. Nothing is
// inserted in chat history until the model has actually finished loading.
export function useModelLoadDialog(model: Model | null, chatId: string, draft: object) {
  const [phase, setPhase] = useState<Phase | null>(null);
  const pending = useRef<Pending | null>(null);
  const name = model?.model ?? "";
  const local = typeof window !== "undefined" &&
    window.OLLAMA_PLATFORM === "harmonyos" && !!model?.digest && !model.isCloud();

  useLayoutEffect(() => {
    setPhase(null);
    return () => {
      const request = pending.current;
      pending.current = null;
      request?.controller.abort();
      request?.ready(false);
    };
  }, [chatId, name, model?.digest, draft]);

  function finish(send: boolean) {
    const request = pending.current;
    if (!request) return;
    pending.current = null;
    if (!send) request.controller.abort();
    setPhase(null);
    request.ready(send);
  }

  async function prepare() {
    if (!local) return true;
    if (pending.current) return false;
    const controller = new AbortController();
    return new Promise<boolean>((ready) => {
      const request = { controller, ready, loading: false };
      pending.current = request;
      setPhase("checking");
      isLoaded(name, controller.signal).then((loaded) => {
        if (pending.current !== request) return;
        if (loaded) finish(true);
        else setPhase("choose");
      }).catch(() => {
        if (pending.current === request) setPhase("failed");
      });
    });
  }

  async function load(keepAlive: Lifetime) {
    const request = pending.current;
    if (!request || request.loading) return;
    request.loading = true;
    setPhase("loading");
    const signal = request.controller.signal;
    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({ model: name, prompt: "", stream: false, keep_alive: keepAlive }),
      });
      if (!response.ok || !(await response.json()).done || !(await isLoaded(name, signal))) {
        throw new Error("load");
      }
      if (pending.current === request) finish(true);
    } catch {
      if (pending.current !== request) return;
      request.loading = false;
      setPhase("failed");
    }
  }

  const loading = phase === "loading";
  const visible = phase !== null && phase !== "checking";
  const cancel = () => finish(false);
  const dialog = visible ? (
    <Dialog open onClose={cancel} className="relative z-50">
      <div className="fixed inset-0 bg-black/25 dark:bg-black/55" aria-hidden="true" />
      <div className="fixed inset-0 flex items-center justify-center overflow-y-auto p-5">
        <DialogPanel className="w-full max-w-sm rounded-2xl bg-white p-6 text-neutral-900 ring-1 ring-black/10 shadow-2xl dark:bg-neutral-800 dark:text-white dark:ring-white/10">
          <DialogTitle className="text-lg font-semibold">
            {loading ? "正在加载模型" : phase === "failed" ? "模型尚未就绪" : "加载模型"}
          </DialogTitle>
          <Description className="mt-2 text-sm text-neutral-600 dark:text-neutral-300">
            <span className="font-medium break-all">{name}</span>
            {loading ? " 加载完成后将自动发送本条消息。" :
              phase === "failed" ? " 暂时无法加载。请检查可用内存和下载状态后重试，消息和附件已保留。" :
              " 尚未载入内存。请选择何时释放内存。"}
          </Description>
          {loading ? (
            <div role="status" className="my-6 flex items-center justify-center gap-3 text-sm">
              <span aria-hidden="true" className="h-5 w-5 animate-spin rounded-full border-2 border-neutral-300 border-t-black dark:border-neutral-600 dark:border-t-white" />
              正在准备模型，请稍候…
            </div>
          ) : (
            <div className="mt-5 flex flex-col gap-2">
              <button type="button" data-autofocus onClick={() => void load("5m")}
                className="rounded-xl bg-neutral-900 px-3 py-3 text-sm font-medium text-white hover:bg-neutral-700 dark:bg-white dark:text-neutral-900 dark:hover:bg-neutral-200">
                加载模型，闲置5分钟后卸载
              </button>
              <button type="button" onClick={() => void load(-1)}
                className="rounded-xl border border-neutral-200 px-3 py-3 text-sm font-medium hover:bg-neutral-100 dark:border-neutral-600 dark:hover:bg-neutral-700">
                加载模型，关闭程序后卸载
              </button>
            </div>
          )}
          <button type="button" onClick={cancel}
            className="mt-2 w-full rounded-xl py-2.5 text-sm text-neutral-600 hover:bg-neutral-100 dark:text-neutral-300 dark:hover:bg-neutral-700">
            {loading ? "取消发送" : "取消"}
          </button>
        </DialogPanel>
      </div>
    </Dialog>
  ) : null;
  return { local, prepare, busy: phase !== null, dialog };
}
