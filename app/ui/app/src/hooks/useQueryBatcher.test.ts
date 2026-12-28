import { QueryClient } from "@tanstack/react-query";
import { Chat, ChatEvent, Message } from "@/gotypes";
import { it, expect, vi } from "vitest";
import { createReplyBatcher } from "./useQueryBatcher";

it("merges a continuous stream, saves trailing text and preserves past messages", () => {
  vi.useFakeTimers();
  const client = new QueryClient();
  try {
    const key = ["chat", "sample"];
    const chat = new Chat({ messages: [{ role: "user", content: "hello" }] });
    client.setQueryData(key, { chat });
    const messages = () =>
      client.getQueryData<{ chat: Chat }>(key)!.chat.messages;
    const batch = createReplyBatcher(client, "sample", "test");
    const add = () =>
      batch.push(new ChatEvent({ eventName: "chat", content: "." }));
    add();
    expect(messages()[1].content).toBe(".");
    for (let i = 0; i < 4; i++) {
      add();
      vi.advanceTimersByTime(8);
    }
    expect(messages()[1].content).toBe(".....");
    add();
    batch.flushBatch();
    expect(messages()[1].content).toBe("......");
    expect(messages()[0]).toBe(chat.messages[0]);
    expect(vi.getTimerCount()).toBe(0);
  } finally {
    client.clear();
    vi.useRealTimers();
  }
});

it("retains reasoning and writes tool calls before their results", () => {
  const client = new QueryClient();
  const key = ["chat", "sample"];
  const chat = new Chat({ messages: [] });
  client.setQueryData(key, { chat });
  const messages = () =>
    client.getQueryData<{ chat: Chat }>(key)!.chat.messages;
  const batch = createReplyBatcher(client, "sample", "gemma4:31b-cloud");
  batch.push(new ChatEvent({ eventName: "chat", thinking: "check" }));
  batch.push(new ChatEvent({ eventName: "thinking", thinking: " file" }));
  batch.push(
    new ChatEvent({
      eventName: "assistant_with_tools",
      toolCalls: [
        { id: "one", function: { name: "read_file", arguments: "{}" } },
      ],
    }),
  );
  expect(messages()[0]).toMatchObject({
    content: "",
    thinking: "check file",
    tool_calls: [{ id: "one" }],
  });
  messages().push(new Message({ role: "tool", content: "contents" }));
  batch.push(new ChatEvent({ eventName: "chat", content: "Done" }));
  batch.flushBatch();
  expect(messages()[2]).toMatchObject({
    content: "Done",
    thinking: "",
    model: "gemma4:31b-cloud",
  });
  client.clear();
});
