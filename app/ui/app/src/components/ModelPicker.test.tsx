import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model } from "@/gotypes";
import { ModelList, ModelPicker } from "./ModelPicker";

const { cancelMessage, state } = vi.hoisted(() => ({
  cancelMessage: vi.fn(),
  state: {
    selectedModel: { model: "qwen2.5:1.5b" } as { model: string } | undefined,
    setSettings: vi.fn(),
  },
}));

vi.mock("@/hooks/useSelectedModel", () => ({
  useSelectedModel: () => ({
    selectedModel: state.selectedModel,
    setSettings: state.setSettings,
    models: [],
    loading: false,
  }),
}));

vi.mock("@/hooks/useChats", () => ({
  useCancelMessage: () => cancelMessage,
  useIsStreaming: () => true,
}));

vi.mock("@/hooks/useCloudStatus", () => ({
  useCloudStatus: () => ({ cloudDisabled: false }),
}));

let queryClient: QueryClient;

beforeEach(() => {
  queryClient = new QueryClient();
  state.selectedModel = { model: "qwen2.5:1.5b" };
  state.setSettings.mockClear();
  cancelMessage.mockClear();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("document", {
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
});

afterEach(() => {
  queryClient.clear();
  vi.unstubAllGlobals();
});

async function renderPicker(chatId: string) {
  let renderer: ReactTestRenderer;
  await act(async () => {
    renderer = create(
      <QueryClientProvider client={queryClient}>
        <ModelPicker chatId={chatId} />
      </QueryClientProvider>,
    );
  });
  const button = renderer!.root.findByType("button");
  await act(async () => button.props.onClick());
  return renderer!;
}

describe("ModelPicker model switching", () => {
  it("cancels the in-flight reply when switching to another model", async () => {
    const renderer = await renderPicker("chat-1");
    try {
      const list = renderer.root.findByType(ModelList);
      await act(async () => {
        list.props.onModelSelect(new Model({ model: "qwen2.5:7b" }));
      });

      expect(cancelMessage).toHaveBeenCalledWith("chat-1");
      expect(state.setSettings).toHaveBeenCalledWith({
        SelectedModel: "qwen2.5:7b",
      });
    } finally {
      await act(async () => renderer.unmount());
    }
  });

  it("does not cancel when selecting the already selected model", async () => {
    state.selectedModel = { model: "qwen2.5:7b" };
    const renderer = await renderPicker("chat-1");
    try {
      const list = renderer.root.findByType(ModelList);
      await act(async () => {
        list.props.onModelSelect(new Model({ model: "qwen2.5:7b" }));
      });

      expect(cancelMessage).not.toHaveBeenCalled();
    } finally {
      await act(async () => renderer.unmount());
    }
  });
});
