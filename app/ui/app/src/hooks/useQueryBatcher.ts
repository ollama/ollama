import type { QueryClient } from "@tanstack/react-query";
import { Chat, Message, type ChatEvent } from "@/gotypes";

// Keep a fixed deadline so a continuous stream cannot starve the UI. Merge
// fragments before copying the conversation, including in very long chats.
export function createReplyBatcher(
  client: QueryClient,
  chatId: string,
  model: string,
) {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  let first = true;
  let pending:
    | Pick<
        ChatEvent,
        | "content"
        | "thinking"
        | "thinkingTimeStart"
        | "thinkingTimeEnd"
        | "toolCalls"
      >
    | undefined;

  const flushBatch = () => {
    clearTimeout(timeout);
    timeout = undefined;
    const event = pending;
    if (!event) return;
    pending = undefined;
    client.setQueryData(["chat", chatId], (old: { chat: Chat } | undefined) => {
      if (!old) return old;
      const messages = [...(old.chat.messages ?? [])];
      const last = messages[messages.length - 1];
      const previous = last?.role === "assistant" ? messages.pop() : undefined;
      messages.push(
        new Message({
          ...previous,
          role: "assistant",
          model,
          content: (previous?.content ?? "") + (event.content ?? ""),
          thinking: (previous?.thinking ?? "") + (event.thinking ?? ""),
          thinkingTimeStart:
            previous?.thinkingTimeStart ?? event.thinkingTimeStart,
          thinkingTimeEnd: event.thinkingTimeEnd ?? previous?.thinkingTimeEnd,
          tool_calls: event.toolCalls ?? previous?.tool_calls,
        }),
      );
      return {
        ...old,
        chat: Object.assign(new Chat(), old.chat, { messages }),
      };
    });
  };
  const push = (event: ChatEvent) => {
    if (!pending) pending = { ...event };
    else {
      pending.content = (pending.content ?? "") + (event.content ?? "");
      pending.thinking = (pending.thinking ?? "") + (event.thinking ?? "");
      pending.thinkingTimeStart ??= event.thinkingTimeStart;
      pending.thinkingTimeEnd =
        event.thinkingTimeEnd ?? pending.thinkingTimeEnd;
      pending.toolCalls = event.toolCalls ?? pending.toolCalls;
    }
    if (first || event.toolCalls?.length) {
      first = false;
      flushBatch();
    } else timeout ??= setTimeout(flushBatch, 32);
  };
  return { push, flushBatch };
}
