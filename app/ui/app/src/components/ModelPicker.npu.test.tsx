import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Model } from "@/gotypes";
import "@/api";
import { ModelList, ModelPicker } from "./ModelPicker";

let selectedModel: Model | null;
vi.mock("@/hooks/useSelectedModel", () => ({
  useSelectedModel: () => ({ selectedModel, models: [], loading: true }),
}));
vi.mock("@/hooks/useCloudStatus", () => ({
  useCloudStatus: () => ({ cloudDisabled: false }),
}));
vi.mock("@tanstack/react-query", () => ({ useQueryClient: () => ({}) }));

vi.mock("@heroicons/react/24/outline", () => ({
  ArrowDownTrayIcon: (props: object) => <span data-icon="download" {...props} />,
}));

vi.mock("@heroicons/react/24/solid", () => ({
  BoltIcon: (props: object) => <span data-icon="bolt" {...props} />,
}));

let tree: ReactTestRenderer;

afterEach(async () => {
  if (tree) {
    await act(async () => tree.unmount());
  }
  vi.unstubAllGlobals();
});

describe("ModelList Kirin NPU lightning badge", () => {
  it("renders download icon for undownloaded, bolt icon for npu_ready cached, and neither for CPU-only downloaded", async () => {
    vi.stubGlobal("document", {
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    });
    const models = [
      new Model({ model: "qwen3.5:9b", digest: "sha256:abc", npu_ready: true }),
      new Model({ model: "qwen3.5:4b" }),
      new Model({ model: "llama3.2:3b", digest: "sha256:def", npu_ready: false }),
    ];

    await act(async () => {
      tree = create(
        <ModelList
          models={models}
          selectedModel={models[0]}
          onModelSelect={vi.fn()}
          cloudDisabled={true}
          isOpen={true}
        />,
      );
    });

    const buttons = tree.root.findAllByType("button");
    expect(buttons).toHaveLength(3);

    // 1) Downloaded + npu_ready => bolt icon only, no download icon
    expect(buttons[0].findAllByProps({ "data-icon": "bolt" })).toHaveLength(1);
    expect(buttons[0].findAllByProps({ "data-icon": "download" })).toHaveLength(0);

    // 2) Undownloaded => download icon only, no bolt icon
    expect(buttons[1].findAllByProps({ "data-icon": "download" })).toHaveLength(1);
    expect(buttons[1].findAllByProps({ "data-icon": "bolt" })).toHaveLength(0);

    // 3) Downloaded + CPU-only => neither icon
    expect(buttons[2].findAllByProps({ "data-icon": "download" })).toHaveLength(0);
    expect(buttons[2].findAllByProps({ "data-icon": "bolt" })).toHaveLength(0);
  });
});

it("tracks download and NPU readiness changes for the same selection", async () => {
  vi.stubGlobal("document", { addEventListener: vi.fn(), removeEventListener: vi.fn() });
  const model = "qwen3.5:9b";
  selectedModel = new Model({ model });
  await act(async () => { tree = create(<ModelPicker />); });
  const badges = () => tree.root.findAllByProps({ "aria-label": "Kirin NPU accelerated" });
  expect(badges()).toHaveLength(0);
  for (const npu_ready of [false, true, false]) {
    selectedModel = new Model({ model, digest: "sha256:abc", npu_ready });
    await act(async () => { tree.update(<ModelPicker />); });
    expect(badges()).toHaveLength(npu_ready ? 1 : 0);
  }
});

it("updates the closed picker badge when the selected model changes", async () => {
  vi.stubGlobal("document", {
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  const ready = new Model({ model: "qwen3.5:9b", digest: "abc", npu_ready: true });
  selectedModel = ready;
  await act(async () => { tree = create(<ModelPicker />); });
  const bolts = () => tree.root.findByProps({ title: "Select model" })
    .findAllByProps({ "data-icon": "bolt" });
  expect(bolts()).toHaveLength(1);

  for (const model of [
    new Model({ model: "cpu", digest: "def", npu_ready: false }),
    new Model({ model: "remote:cloud", digest: "ghi", npu_ready: true }),
    new Model({ model: "pending", npu_ready: true }),
    null,
  ]) {
    selectedModel = model;
    await act(async () => { tree.update(<ModelPicker />); });
    expect(bolts()).toHaveLength(0);
  }

  selectedModel = ready;
  await act(async () => { tree.update(<ModelPicker isDisabled />); });
  expect(bolts()).toHaveLength(0);
});
