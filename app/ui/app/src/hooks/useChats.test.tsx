import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Chat, Message } from "@/gotypes";
import {
  StreamingProvider,
  useStreamingContext,
} from "@/contexts/StreamingContext";
import { useCancelMessage } from "./useChats";

let queryClient: QueryClient;

beforeEach(() => {
  queryClient = new QueryClient();
});

afterEach(() => {
  queryClient.clear();
  vi.unstubAllGlobals();
});

function message(overrides: Partial<Message>): Message {
  return new Message({
    role: "assistant",
    content: "",
    thinking: "",
    stream: false,
    ...overrides,
  });
}

async function cancelInChat(
  messages: Message[],
): Promise<{ controller: AbortController; signalAborted: boolean }> {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  queryClient.setQueryData(["chat", "chat-1"], {
    chat: new Chat({ id: "chat-1", messages }),
  });

  let cancel: ((chatId: string) => void) | undefined;
  let context: ReturnType<typeof useStreamingContext> | undefined;
  function Harness() {
    context = useStreamingContext();
    cancel = useCancelMessage();
    return null;
  }

  let renderer: ReactTestRenderer | undefined;
  let controller = new AbortController();
  try {
    await act(async () => {
      renderer = create(
        <QueryClientProvider client={queryClient}>
          <StreamingProvider>
            <Harness />
          </StreamingProvider>
        </QueryClientProvider>,
      );
    });
    await act(async () => {
      controller = new AbortController();
      context!.setStreamingChatIds(new Set(["chat-1"]));
      context!.setAbortControllers(new Map([["chat-1", controller]]));
    });
    await act(async () => {
      cancel!("chat-1");
    });
    return { controller, signalAborted: controller.signal.aborted };
  } finally {
    await act(async () => renderer?.unmount());
  }
}

describe("useCancelMessage", () => {
  it("removes an empty assistant reply and keeps the user message", async () => {
    const result = await cancelInChat([
      message({ role: "user", content: "hi" }),
      message({
        role: "assistant",
        content: "",
        model: "qwen2.5:1.5b",
      }),
    ]);

    expect(result.signalAborted).toBe(true);
    const data = queryClient.getQueryData<{ chat: Chat }>(["chat", "chat-1"]);
    expect(data?.chat.messages).toHaveLength(1);
    expect(data?.chat.messages[0]).toMatchObject({
      role: "user",
      content: "hi",
    });
  });

  it("keeps a partial assistant reply when cancelling", async () => {
    await cancelInChat([
      message({ role: "user", content: "hi" }),
      message({
        role: "assistant",
        content: "partial answer",
        model: "qwen2.5:1.5b",
      }),
    ]);

    const data = queryClient.getQueryData<{ chat: Chat }>(["chat", "chat-1"]);
    expect(data?.chat.messages).toHaveLength(2);
    expect(data?.chat.messages[1]).toMatchObject({
      role: "assistant",
      content: "partial answer",
      model: "qwen2.5:1.5b",
    });
  });
});
