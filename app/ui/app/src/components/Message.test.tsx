import { renderToStaticMarkup } from "react-dom/server";
import type React from "react";
import { describe, expect, it, vi } from "vitest";

vi.mock("streamdown", () => ({
  Streamdown: (props: { children?: React.ReactNode }) => props.children,
  defaultRehypePlugins: {
    katex: "katex",
    raw: "raw",
  },
  defaultRemarkPlugins: {
    gfm: "gfm",
    math: "math",
  },
}));

import { Message as MessageType } from "@/gotypes";
import MessageList from "./MessageList";
import Message from "./Message";

function createMessage(overrides: Partial<MessageType>): MessageType {
  const now = new Date().toISOString();
  return new MessageType({
    role: "assistant",
    content: "Hello",
    thinking: "",
    stream: false,
    created_at: now,
    updated_at: now,
    ...overrides,
  });
}

describe("assistant message model label", () => {
  it("shows which model produced an assistant reply", () => {
    const html = renderToStaticMarkup(
      <Message
        message={createMessage({
          role: "assistant",
          content: "Hi there",
          model: "qwen2.5:7b",
        })}
        isStreaming={false}
      />,
    );

    expect(html).toContain('data-role="assistant-model"');
    expect(html).toContain("qwen2.5:7b");
  });

  it("labels each reply in a chat that mixes models", () => {
    const html = renderToStaticMarkup(
      <MessageList
        messages={[
          createMessage({ role: "user", content: "hi" }),
          createMessage({
            role: "assistant",
            content: "first",
            model: "qwen2.5:1.5b",
          }),
          createMessage({ role: "user", content: "hi 7b" }),
          createMessage({
            role: "assistant",
            content: "second",
            model: "qwen2.5:7b",
          }),
        ]}
        spacerHeight={0}
        isStreaming={false}
        onEditMessage={() => undefined}
        editingMessageIndex={undefined}
        error={null}
        browserToolResult={undefined}
      />,
    );

    expect(html.match(/data-role="assistant-model"/g)).toHaveLength(2);
    expect(html).toContain("qwen2.5:1.5b");
    expect(html).toContain("qwen2.5:7b");
  });

  it("does not show a model label on user messages", () => {
    const html = renderToStaticMarkup(
      <Message
        message={createMessage({
          role: "user",
          content: "hi",
          model: "qwen2.5:7b",
        })}
        isStreaming={false}
      />,
    );

    expect(html).not.toContain('data-role="assistant-model"');
  });
});
