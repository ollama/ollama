import type { PropsWithChildren } from "react";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Model } from "@/gotypes";
import { useModelLoadDialog } from "./ModelLoadDialog";

vi.mock("@headlessui/react", () => {
  const Wrap = ({ children }: PropsWithChildren) => <div>{children}</div>;
  return { Dialog: Wrap, DialogPanel: Wrap, Description: Wrap, DialogTitle: Wrap };
});

const name = "qwen4:35b";
const local = { model: name, digest: "sha256:abc", isCloud: () => false } as Model;
const message = { content: "你好", attachments: [{ filename: "设计方案.md" }] };
const idle = "加载模型，闲置5分钟后卸载";
const exit = "加载模型，关闭程序后卸载";
let tree: ReactTestRenderer;
let state: ReturnType<typeof useModelLoadDialog>;
let model: Model;
const fetcher = vi.fn();
const submit = vi.fn();
const ps = (loaded?: string) => Response.json({ models: loaded ? [{ name: loaded }] : [] });

function Probe({ chat = "new" }: { chat?: string }) {
  state = useModelLoadDialog(model, chat, message);
  return state.dialog;
}
async function render(chat?: string) {
  await act(async () => { tree = create(<Probe chat={chat} />); });
}
async function send() {
  await act(async () => {
    void state.prepare().then((ok) => { if (ok) submit(message); });
  });
}
function button(label: string) {
  const btn = tree.root.findAllByType("button").find((b) => b.children.includes(label));
  expect(btn).toBeDefined();
  return btn!;
}
async function click(label: string) {
  await act(async () => { button(label).props.onClick(); });
}
beforeEach(() => {
  model = local;
  submit.mockReset();
  fetcher.mockReset();
  vi.stubGlobal("fetch", fetcher);
  vi.stubGlobal("window", { OLLAMA_PLATFORM: "harmonyos" });
});
afterEach(async () => {
  if (tree) await act(async () => tree.unmount());
  vi.unstubAllGlobals();
});

describe("HarmonyOS chat model loading", () => {
  it.each([[idle, "5m"], [exit, -1]] as const)("submits exactly once after %s", async (label, policy) => {
    let resolve!: (r: Response) => void;
    const pending = new Promise<Response>((done) => { resolve = done; });
    fetcher.mockResolvedValueOnce(ps("other:latest"))
      .mockReturnValueOnce(pending).mockResolvedValueOnce(ps(name));
    await render();
    await send();
    await send();
    expect(fetcher).toHaveBeenCalledTimes(1);
    const choose = button(label);
    await act(async () => {
      choose.props.onClick();
      choose.props.onClick();
    });
    expect(tree.root.findByProps({ role: "status" })).toBeDefined();
    expect(submit).not.toHaveBeenCalled();
    expect(fetcher.mock.calls[1][0]).toBe("/api/generate");
    expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({
      model: name, keep_alive: policy, prompt: "", stream: false,
    });
    await act(async () => resolve(Response.json({ done: true })));
    expect(fetcher).toHaveBeenCalledTimes(3);
    expect(submit).toHaveBeenCalledExactlyOnceWith(message);
    expect(state.busy).toBe(false);
  });
  it("cancels before load, preserving the draft for the next submit", async () => {
    fetcher.mockResolvedValueOnce(ps()).mockResolvedValueOnce(ps(name));
    await render();
    await send();
    await click("取消");
    expect(submit).not.toHaveBeenCalled();
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(state.dialog).toBeNull();
    await send();
    expect(submit).toHaveBeenCalledExactlyOnceWith(message);
  });
  it("skips the dialog for a warm model including an implicit latest tag", async () => {
    model = { ...local, model: "example" } as Model;
    fetcher.mockResolvedValueOnce(ps("example:latest"));
    await render();
    await send();
    expect(submit).toHaveBeenCalledExactlyOnceWith(message);
    expect(state.dialog).toBeNull();
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
  it("allows retry on load failure without submitting or clearing the draft", async () => {
    fetcher.mockResolvedValueOnce(ps()).mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(Response.json({ done: true })).mockResolvedValueOnce(ps(name));
    await render();
    await send();
    await click(idle);
    expect(submit).not.toHaveBeenCalled();
    expect(JSON.stringify(tree.toJSON())).toContain("模型尚未就绪");
    await click(exit);
    expect(submit).toHaveBeenCalledExactlyOnceWith(message);
  });
  it("will not send if the model is missing after a successful load response", async () => {
    fetcher.mockResolvedValueOnce(ps()).mockResolvedValueOnce(Response.json({ done: true }))
      .mockResolvedValueOnce(ps());
    await render();
    await send();
    await click(exit);
    expect(submit).not.toHaveBeenCalled();
    await click("取消");
    expect(state.busy).toBe(false);
  });
  it.each(["cancel", "navigation"])("discards late load completion on %s", async (reason) => {
    let finish!: (v: Response) => void;
    fetcher.mockResolvedValueOnce(ps()).mockReturnValueOnce(new Promise<Response>((resolve) => { finish = resolve; }));
    await render();
    await send();
    await click(idle);
    if (reason === "cancel") await click("取消发送");
    else await act(async () => tree.update(<Probe chat="other" />));
    expect(fetcher.mock.calls[1][1].signal.aborted).toBe(true);
    await act(async () => finish(Response.json({ done: true })));
    expect(submit).not.toHaveBeenCalled();
    expect(state.dialog).toBeNull();
  });
  it.each(["darwin", "cloud", "download"])("keeps the existing %s path", async (kind) => {
    if (kind === "darwin") vi.stubGlobal("window", { OLLAMA_PLATFORM: "darwin" });
    if (kind === "cloud") model = { ...local, isCloud: () => true } as Model;
    if (kind === "download") model = { ...local, digest: "" } as Model;
    await render();
    expect(state.local).toBe(false);
    await send();
    expect(submit).toHaveBeenCalledExactlyOnceWith(message);
    expect(fetcher).not.toHaveBeenCalled();
  });
});
