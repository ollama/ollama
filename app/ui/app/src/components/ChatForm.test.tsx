import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, describe, expect, it, vi } from "vitest";
import { File, Message } from "@/gotypes";
import ChatForm from "./ChatForm";

vi.mock("@tanstack/react-router", () => ({ useNavigate: () => vi.fn() }));
vi.mock("@/components/ModelPicker", () => ({ ModelPicker: () => null }));
vi.mock("@/components/WebSearchButton", () => ({
  WebSearchButton: () => null,
}));
vi.mock("@/components/ImageThumbnail", () => ({ ImageThumbnail: () => null }));
vi.mock("@/hooks/useChats", () => ({
  useSendMessage: () => ({ mutate: vi.fn() }),
  useIsStreaming: () => false,
  useCancelMessage: () => vi.fn(),
}));
vi.mock("@/hooks/useSelectedModel", () => ({
  useSelectedModel: () => ({
    selectedModel: { model: "test", isCloud: () => false },
  }),
}));
vi.mock("@/hooks/useModelCapabilities", () => ({
  useHasVisionCapability: () => true,
  useHasToolsCapability: () => false,
}));
vi.mock("@/hooks/useUser", () => ({
  useUser: () => ({ isAuthenticated: true, isLoading: false }),
}));
vi.mock("@/hooks/useSettings", () => ({
  useSettings: () => ({ settings: {}, setSettings: vi.fn() }),
}));
vi.mock("@/hooks/useCloudStatus", () => ({
  useCloudStatus: () => ({ cloudDisabled: false }),
}));

describe("ChatForm", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("submits kept files with their position in the edited message", async () => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("window", new EventTarget());
    vi.stubGlobal("document", new EventTarget());
    const onSubmit = vi.fn();
    const editingMessage = {
      content: "compare",
      index: 0,
      originalMessage: new Message({
        role: "user",
        content: "compare",
        attachments: [
          new File({ filename: "image.png" }),
          new File({ filename: "image.png" }),
        ],
      }),
    };

    let renderer!: ReactTestRenderer;
    await act(async () => {
      renderer = create(<ChatForm hasMessages onSubmit={onSubmit} />);
    });
    await act(async () => {
      renderer.update(
        <ChatForm
          hasMessages
          onSubmit={onSubmit}
          editingMessage={editingMessage}
        />,
      );
    });
    await act(async () => {
      renderer.root
        .findAllByProps({ "aria-label": "Remove image.png" })[0]
        .props.onClick();
    });
    await act(async () => {
      renderer.root.findByType("textarea").props.onKeyDown({
        key: "Enter",
        shiftKey: false,
        preventDefault: vi.fn(),
      });
    });

    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit.mock.calls[0][1].attachments).toEqual([
      { filename: "image.png", data: new Uint8Array(0), index: 1 },
    ]);
    await act(async () => renderer.unmount());
  });
});
