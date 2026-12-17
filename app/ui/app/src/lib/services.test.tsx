import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { HarmonyServices } from "./services";
vi.mock("@/components/ui/button", () => ({ Button: (p: object) => <button {...p} /> }));
let tree: ReactTestRenderer | undefined;
const state = { ollama: { state: "ready" } };
beforeEach(() => {
  vi.useFakeTimers(); vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("window", { setInterval, clearInterval });
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => state })));
});
afterEach(async () => { if (tree) await act(async () => tree!.unmount()); tree = undefined; vi.unstubAllGlobals(); vi.useRealTimers(); });
async function mount() { await act(async () => { tree = create(<HarmonyServices />); }); }
it("keeps service controls collapsed on initial Settings load", async () => {
  await mount(); expect(tree!.root.findByType("details").props.open).toBeUndefined();
});
it("renders only Ollama service lifecycle controls without independent llama-server", async () => {
  await mount();
  expect(tree!.root.findByProps({ "aria-label": "ollama service status" }).children).toEqual(["ready"]);
  expect(tree!.root.findAllByProps({ "aria-label": "llama service status" })).toHaveLength(0);
  expect(tree!.root.findAllByProps({ "aria-label": "Standalone GGUF path" })).toHaveLength(0);
  expect(JSON.stringify(tree!.toJSON())).not.toMatch(/standalone|llama-server/i);
});
it.each(["start", "stop", "restart"])("dispatches only the Ollama %s action", async (action) => {
  await mount();
  await act(async () => tree!.root.findByProps({ "aria-label": `${action} ollama service` }).props.onClick());
  const requests = vi.mocked(fetch).mock.calls.filter(c => c[1]?.method === "POST");
  expect(requests).toHaveLength(1);
  const body = JSON.parse(requests[0][1]!.body as string);
  expect(body).toEqual({ service: "ollama", action });
});
it("reports service request errors", async () => {
  await mount(); vi.mocked(fetch).mockResolvedValueOnce({ ok: false, text: async () => "service busy" } as Response);
  await act(async () => tree!.root.findByProps({ "aria-label": "restart ollama service" }).props.onClick());
  expect(tree!.root.findByProps({ role: "alert" }).children.join("")).toContain("service busy");
});
it("clears its polling timer on unmount", async () => {
  await mount(); await act(async () => tree!.unmount()); tree = undefined; expect(vi.getTimerCount()).toBe(0);
});
