import { useNavigate, useLocation } from "@tanstack/react-router";
import { useLayoutEffect, useState } from "react";
import {
  ChatBubbleLeftRightIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CodeBracketIcon,
} from "@heroicons/react/24/outline";
import { useProject } from "@/hooks/useProject";
import { useIsStreaming } from "@/hooks/useChats";

import { studioSearch } from "@/lib/studio";
import { navigation } from "@/lib/chatSession";

export function WindowToolbar({ chatId }: { chatId?: string }) {
  const path = useLocation({
    select: (l) =>
      l.pathname === "/studio" || l.pathname === "/models"
        ? l.pathname + (l.searchStr ?? "")
        : l.pathname,
  });
  const navigate = useNavigate();
  const [history, setHistory] = useState(() => ({
    back: navigation.index > 0,
    forward: navigation.canGoForward,
  }));
  const id = chatId ?? navigation.lastChatId;
  const { project, setCodeMode } = useProject(id);
  const streaming = useIsStreaming(id);
  useLayoutEffect(() => {
    navigation.visit(path, chatId);
    setHistory({
      back: navigation.index > 0,
      forward: navigation.canGoForward,
    });
  }, [path, chatId]);
  const go = (delta: -1 | 1) => {
    const destination = navigation.move(delta);
    if (!destination) return;
    const [to, query] = destination.split("?", 2);
    if (to === "/studio" || to === "/models") {
      const params = new URLSearchParams(query);
      void navigate({
        to,
        search: studioSearch({
          task: params.get("task"),
          model: params.get("model"),
        }),
      });
    } else void navigate({ to });
  };
  const choose = (code: boolean) => {
    setCodeMode(code);
    if (!chatId) void navigate({ to: "/c/$chatId", params: { chatId: id } });
    else
      document
        .querySelector<HTMLTextAreaElement>(".composer textarea")
        ?.focus({ preventScroll: true });
  };
  return (
    <>
      <button
        className="window-button"
        type="button"
        aria-label="Back"
        title="Back"
        disabled={!history.back}
        onClick={() => go(-1)}
      >
        <ChevronLeftIcon />
      </button>
      <button
        className="window-button"
        type="button"
        aria-label="Forward"
        title="Forward"
        disabled={!history.forward}
        onClick={() => go(1)}
      >
        <ChevronRightIcon />
      </button>
      <div
        role="group"
        aria-label="Conversation mode"
        className="mode-switch ml-2 relative flex isolate rounded-[10px] bg-black/[.05] dark:bg-white/[.06]"
        data-code={!!project}
        data-active={!!chatId}
      >
        <button
          type="button"
          aria-label="Chat"
          title="Chat"
          aria-pressed={!!chatId && !project}
          disabled={streaming && !!project}
          onClick={() => choose(false)}
        >
          <ChatBubbleLeftRightIcon />
        </button>
        <button
          type="button"
          aria-label="Code"
          title="Code"
          aria-pressed={!!chatId && !!project}
          disabled={streaming && !project}
          onClick={() => choose(true)}
        >
          <CodeBracketIcon />
        </button>
      </div>
    </>
  );
}
