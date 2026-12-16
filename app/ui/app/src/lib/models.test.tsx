import { act, create, type ReactTestRenderer } from "react-test-renderer";
import type { PropsWithChildren } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelsPage, requireHarmonyModelsRoute } from "@/routes/models";

const mocks = vi.hoisted(() => ({
  refetch: vi.fn().mockResolvedValue(undefined),
  invalidateQueries: vi.fn().mockResolvedValue(undefined),
  setSettings: vi.fn().mockResolvedValue(undefined),
  selectedModel: "ready:latest",
  recommendations: [] as { model: string; description: string }[],
  models: [{name:"ready:latest",size:100,npu_ready:false}],
  download: vi.fn().mockResolvedValue(undefined),
  import: vi.fn().mockResolvedValue("harmony-import-test:latest"),
  tasks: [{model:"pending:latest",status:"paused",digests:{one:{total:100,completed:50}}}],
}));
vi.mock("@tanstack/react-query", () => ({
  useQuery: () => ({data:{
    models:mocks.models,loaded:new Set(),downloads:mocks.tasks,
  },refetch:mocks.refetch}),
  useQueryClient: () => ({invalidateQueries: mocks.invalidateQueries}),
}));
vi.mock("@/hooks/useFeaturedModels", () => ({
  useFeaturedModels: () => ({ data: mocks.recommendations }),
}));
vi.mock("@/hooks/useSettings", () => ({
  useSettings: () => ({
    settings: {selectedModel: mocks.selectedModel},
    setSettings: mocks.setSettings,
  }),
}));
vi.mock("@tanstack/react-router", () => ({createFileRoute: () => (options: object) => options,
  redirect: (options: object) => ({redirect: options})}));
vi.mock("@/components/AppSidebar", () => ({AppSidebar: () => <nav />}));
vi.mock("@/components/layout/layout", () => ({SidebarLayout: ({children}: PropsWithChildren) => <div>{children}</div>}));
vi.mock("@/components/ui/button", () => ({Button: "button"}));
vi.mock("@/lib/model-download", () => ({downloadModel: mocks.download}));
vi.mock("@/lib/model-import", () => ({importGGUF: mocks.import}));
let tree: ReactTestRenderer;
beforeEach(() => {
  mocks.download.mockReset().mockResolvedValue(undefined);
  mocks.import.mockReset().mockResolvedValue("harmony-import-test:latest");
  mocks.refetch.mockClear();
  mocks.invalidateQueries.mockClear();
  mocks.setSettings.mockClear();
  mocks.selectedModel = "ready:latest";
  mocks.recommendations = [];
  mocks.tasks[0].model = "pending:latest";
  mocks.models = [{name:"ready:latest",size:100,npu_ready:false}];
  mocks.tasks[0].status="paused"; vi.stubGlobal("fetch", vi.fn(async () => new Response(null,{status:204}))); });
afterEach(async () => { if(tree) await act(async () => tree.unmount()); vi.unstubAllGlobals(); });
async function render() { await act(async () => {tree=create(<ModelsPage />);}); }
describe("HarmonyOS X90 recommendation", () => {
  const local = {
    model: "qwen4:35b",
    description: "Qwen4-35B-A3B · Unsloth UD-Q4_K_M · ModelScope · 35.18 GB (2 GGUF files) · Kirin X90 local text chat",
  };
  const download = { "aria-label": "Download Qwen4 35B A3B" };
  it("uses the same cancellable download as a manual pull and never starts automatically", async () => {
    mocks.recommendations = [local];
    await render();
    const text = JSON.stringify(tree.toJSON());
    expect(text).toContain("Unsloth UD-Q4_K_M · ModelScope · 35.18 GB");
    expect(text).toContain("Kirin X90 PCs with 32 GB");
    expect(mocks.download).not.toHaveBeenCalled();
    await act(async () => tree.root.findByProps(download).props.onClick());
    expect(mocks.download).toHaveBeenCalledWith("qwen4:35b", expect.any(AbortSignal), expect.any(Function));
    expect(mocks.setSettings).not.toHaveBeenCalled();
    expect(mocks.refetch).toHaveBeenCalled();
    expect(mocks.invalidateQueries).toHaveBeenCalledWith({queryKey: ["models"]});
  });
  it("selects the first local model after a successful resume", async () => {
    mocks.models = [];
    mocks.selectedModel = "kimi-k2.6:cloud";
    mocks.tasks[0].model = local.model;
    await render();
    await act(async () => tree.root.findByProps({"aria-label":"Resume download qwen4:35b"}).props.onClick());
    expect(mocks.setSettings).toHaveBeenCalledExactlyOnceWith({SelectedModel: local.model});
  });
  it("does not select an incomplete local model", async () => {
    mocks.models = [];
    mocks.recommendations = [local];
    mocks.download.mockRejectedValueOnce(new Error("interrupted"));
    await render();
    await act(async () => tree.root.findByProps(download).props.onClick());
    expect(mocks.setSettings).not.toHaveBeenCalled();
  });
  it("does not advertise the local download for a generic registry tag", async () => {
    mocks.recommendations = [{ ...local, description: "Library model" }];
    await render();
    expect(tree.root.findAllByProps(download)).toHaveLength(0);
  });
  it("leaves an installed tag to the existing Load and Delete actions", async () => {
    mocks.recommendations = [local];
    mocks.models = [{name: local.model, size: 35184587040, npu_ready: true}];
    await render();
    expect(tree.root.findAllByProps(download)).toHaveLength(0);
    expect(tree.root.findAllByProps({"aria-label":"Delete qwen4:35b"})).toHaveLength(1);
    expect(tree.root.findAllByProps({"aria-label":"Load qwen4:35b"})).toHaveLength(1);
  });
  it.each(["downloading", "paused", "failed"])("uses existing incomplete task actions when %s", async status => {
    mocks.recommendations = [local];
    mocks.tasks[0].model = local.model;
    mocks.tasks[0].status = status;
    await render();
    expect(tree.root.findAllByProps(download)).toHaveLength(0);
    const resume = tree.root.findByProps({"aria-label":"Resume download qwen4:35b"});
    expect(resume.props.disabled).toBe(status === "downloading");
    if (status === "paused") {
      await act(async () => resume.props.onClick());
      expect(mocks.download).toHaveBeenCalledWith(local.model, expect.any(AbortSignal), expect.any(Function));
    }
  });
});

describe("persistent incomplete downloads", () => {
  it.each(["windows", "darwin", undefined])("rejects the HarmonyOS route on %s before fetching", platform => {
    vi.stubGlobal("window", {OLLAMA_PLATFORM: platform});
    expect(() => requireHarmonyModelsRoute()).toThrow();
    expect(fetch).not.toHaveBeenCalled();
  });
  it("allows the route only on HarmonyOS", () => {
    vi.stubGlobal("window", {OLLAMA_PLATFORM: "harmonyos"});
    expect(() => requireHarmonyModelsRoute()).not.toThrow();
    expect(fetch).not.toHaveBeenCalled();
  });
  it("selects a single GGUF and delegates to the import adapter", async () => {
    await render();
    const source = {name:"test.gguf",size:32};
    const target = {files:[source],value:"chosen"};
    await act(async () => tree.root.findByProps({"aria-label":"GGUF file to import"}).props.onChange({target}));
    expect(target.value).toBe("");
    expect(mocks.import).toHaveBeenCalledWith(source,expect.any(AbortSignal),expect.any(Function));
    expect(mocks.refetch).toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });
  it("offers Resume instead of Load for an incomplete model", async () => {
    await render();
    expect(tree.root.findAllByProps({"aria-label":"Load pending:latest"})).toHaveLength(0);
    expect(tree.root.findAllByProps({"aria-label":"Load ready:latest"})).toHaveLength(1);
    await act(async () => tree.root.findByProps({"aria-label":"Resume download pending:latest"}).props.onClick());
    expect(mocks.download).toHaveBeenCalledWith("pending:latest",expect.any(AbortSignal),expect.any(Function));
    expect(fetch).not.toHaveBeenCalled();
    expect(mocks.refetch).toHaveBeenCalled();
  });
  it("requires confirmation and only forgets the record", async () => {
    await render();
    await act(async () => tree.root.findByProps({"aria-label":"Forget download pending:latest"}).props.onClick());
    expect(fetch).not.toHaveBeenCalled();
    const confirm=tree.root.findAllByType("button").find(button=>button.children.includes("Confirm forget record"));
    expect(confirm).toBeDefined();
    await act(async () => confirm!.props.onClick());
    expect(fetch).toHaveBeenCalledWith("/api/harmony/downloads",expect.objectContaining({method:"DELETE",body:'{"model":"pending:latest"}'}));
  });
  it("disables a second request for an already active task", async () => {
    mocks.tasks[0].status="downloading"; await render();
    expect(tree.root.findByProps({"aria-label":"Resume download pending:latest"}).props.disabled).toBe(true);
    expect(tree.root.findByProps({"aria-label":"Forget download pending:latest"}).props.disabled).toBe(true);
  });
  it("hides completed task records from incomplete rows", async () => {
    mocks.tasks[0].status="completed"; await render();
    expect(tree.root.findAllByProps({"aria-label":"Incomplete download pending:latest"})).toHaveLength(0);
  });
  it("clears selectedModel and invalidates models query when deleting the selected model", async () => {
    mocks.selectedModel = "ready";
    await render();
    await act(async () => tree.root.findByProps({"aria-label":"Delete ready:latest"}).props.onClick());
    const confirm = tree.root.findAllByType("button").find(button => button.children.includes("Confirm delete"));
    expect(confirm).toBeDefined();
    await act(async () => confirm!.props.onClick());
    expect(fetch).toHaveBeenCalledWith("/api/delete", expect.objectContaining({method:"DELETE",body:'{"model":"ready:latest"}'}));
    expect(mocks.setSettings).toHaveBeenCalledWith({SelectedModel: ""});
    expect(mocks.invalidateQueries).toHaveBeenCalledWith({queryKey: ["models"]});
  });
  it("shows Kirin NPU lightning badge only for npu_ready models", async () => {
    mocks.models = [
      {name:"qwen3.5:9b",size:5000,npu_ready:true},
      {name:"cpu-only:latest",size:1000,npu_ready:false},
    ];
    await render();
    expect(tree.root.findAllByProps({"aria-label":"Kirin NPU accelerated qwen3.5:9b"})).toHaveLength(1);
    expect(tree.root.findAllByProps({"aria-label":"Kirin NPU accelerated cpu-only:latest"})).toHaveLength(0);
  });
});
