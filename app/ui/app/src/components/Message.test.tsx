import { Message as MessageType, ToolCall, ToolFunction } from "@/gotypes";
import type React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("streamdown", () => ({
  Streamdown: ({ children }: { children?: React.ReactNode }) => children,
  defaultRehypePlugins: { katex: "katex", raw: "raw" },
  defaultRemarkPlugins: { gfm: "gfm", math: "math" },
}));

import Message from "./Message";

describe("Message model footer", () => {
  it("shows the model name below completed assistant responses", () => {
    const html = renderToStaticMarkup(
      <Message
        message={
          new MessageType({
            role: "assistant",
            content: "Hello there",
            thinking: "",
            stream: false,
            model: "qwen3:8b",
          })
        }
        isStreaming={false}
      />,
    );

    expect(html).toContain("qwen3:8b");
    expect(html).toContain('title="Copy"');
  });

  it("hides the model footer while an assistant response is still streaming", () => {
    const html = renderToStaticMarkup(
      <Message
        message={
          new MessageType({
            role: "assistant",
            content: "Partial output",
            thinking: "",
            stream: true,
            model: "qwen3:8b",
          })
        }
        isStreaming={true}
      />,
    );

    expect(html).not.toContain("qwen3:8b");
    expect(html).not.toContain('title="Copy"');
  });

  it("omits the model footer on user messages and tool-calling turns", () => {
    const userHtml = renderToStaticMarkup(
      <Message
        message={
          new MessageType({
            role: "user",
            content: "Prompt",
            thinking: "",
            stream: false,
            model: "qwen3:8b",
          })
        }
        isStreaming={false}
      />,
    );

    const toolTurnHtml = renderToStaticMarkup(
      <Message
        message={
          new MessageType({
            role: "assistant",
            content: "Checking...",
            thinking: "",
            stream: false,
            model: "qwen3:8b",
            tool_calls: [
              new ToolCall({
                type: "function",
                function: new ToolFunction({
                  name: "web_search",
                  arguments: '{"query":"ollama"}',
                }),
              }),
            ],
          })
        }
        isStreaming={false}
      />,
    );

    expect(userHtml).not.toContain("qwen3:8b");
    expect(toolTurnHtml).not.toContain("qwen3:8b");
  });
});
