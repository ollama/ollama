import { ChatsResponse } from "@/gotypes";
import type React from "react";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, describe, expect, it, vi } from "vitest";

const { useChatsMock } = vi.hoisted(() => ({
  useChatsMock: vi.fn(),
}));

vi.mock("@/hooks/useChats", () => ({
  useChats: useChatsMock,
}));

vi.mock("@/hooks/useRenameChat", () => ({
  useRenameChat: () => ({ mutateAsync: vi.fn() }),
}));

vi.mock("@/hooks/useDeleteChat", () => ({
  useDeleteChat: () => ({ mutateAsync: vi.fn() }),
}));

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({
    prefetchQuery: vi.fn(),
    setQueryData: vi.fn(),
    invalidateQueries: vi.fn(),
  }),
}));

vi.mock("@/components/ui/link", () => ({
  Link: ({ children }: { children?: React.ReactNode }) => <a>{children}</a>,
}));

import { ChatSidebar } from "./ChatSidebar";

function sampleChats() {
  const now = new Date();
  return new ChatsResponse({
    chatInfos: [
      {
        id: "chat-1",
        title: "Docker networking",
        userExcerpt: "How do I bind to localhost?",
        createdAt: now.toISOString(),
        updatedAt: now.toISOString(),
      },
      {
        id: "chat-2",
        title: "Weekend notes",
        userExcerpt: "Help me write a Python async scraper",
        createdAt: now.toISOString(),
        updatedAt: now.toISOString(),
      },
    ],
  });
}

describe("ChatSidebar search", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("filters chats by title or excerpt and shows an empty state when unmatched", async () => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    useChatsMock.mockReturnValue({
      data: sampleChats(),
      isLoading: false,
      error: null,
    });

    let renderer: ReactTestRenderer | undefined;
    try {
      await act(async () => {
        renderer = create(<ChatSidebar />);
      });

      const searchInput = renderer!.root.find(
        (node) =>
          node.type === "input" && node.props["aria-label"] === "Search chats",
      );

      // Match by title
      await act(async () => {
        searchInput.props.onChange({ target: { value: "docker" } });
      });
      let text = JSON.stringify(renderer!.toJSON());
      expect(text).toContain("Docker networking");
      expect(text).not.toContain("Weekend notes");

      // Match by userExcerpt
      await act(async () => {
        searchInput.props.onChange({ target: { value: "PYTHON" } });
      });
      text = JSON.stringify(renderer!.toJSON());
      expect(text).toContain("Weekend notes");
      expect(text).not.toContain("Docker networking");

      // Unmatched query
      await act(async () => {
        searchInput.props.onChange({ target: { value: "nonexistent" } });
      });
      text = JSON.stringify(renderer!.toJSON());
      expect(text).toContain("No matching chats");

      // Clear button restores all chats
      const clearButton = renderer!.root.find(
        (node) =>
          node.type === "button" && node.props["aria-label"] === "Clear search",
      );
      await act(async () => {
        clearButton.props.onClick();
      });
      text = JSON.stringify(renderer!.toJSON());
      expect(text).toContain("Docker networking");
      expect(text).toContain("Weekend notes");
    } finally {
      await act(async () => renderer?.unmount());
    }
  });

  it("clears search on Escape and stops propagation when query is non-empty", async () => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    useChatsMock.mockReturnValue({
      data: sampleChats(),
      isLoading: false,
      error: null,
    });

    let renderer: ReactTestRenderer | undefined;
    try {
      await act(async () => {
        renderer = create(<ChatSidebar />);
      });

      const searchInput = () =>
        renderer!.root.find(
          (node) =>
            node.type === "input" &&
            node.props["aria-label"] === "Search chats",
        );

      await act(async () => {
        searchInput().props.onChange({ target: { value: "docker" } });
      });
      expect(searchInput().props.value).toBe("docker");

      const preventDefault = vi.fn();
      const stopPropagation = vi.fn();
      await act(async () => {
        searchInput().props.onKeyDown({
          key: "Escape",
          preventDefault,
          stopPropagation,
        });
      });

      expect(preventDefault).toHaveBeenCalledTimes(1);
      expect(stopPropagation).toHaveBeenCalledTimes(1);
      expect(searchInput().props.value).toBe("");

      // Second Escape on empty input should not swallow propagation
      const emptyPrevent = vi.fn();
      const emptyStop = vi.fn();
      await act(async () => {
        searchInput().props.onKeyDown({
          key: "Escape",
          preventDefault: emptyPrevent,
          stopPropagation: emptyStop,
        });
      });
      expect(emptyPrevent).not.toHaveBeenCalled();
      expect(emptyStop).not.toHaveBeenCalled();
    } finally {
      await act(async () => renderer?.unmount());
    }
  });
});
