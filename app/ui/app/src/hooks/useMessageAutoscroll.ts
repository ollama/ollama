import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { useLocation } from "@tanstack/react-router";
import { readingPositions } from "@/lib/chatSession";
import { messagePage, pageStart, pageEnd } from "@/lib/messageWindow";
import type { Message } from "@/gotypes";

// A missing position means follow the latest reply. Observe the list once,
// instead of observing every message again for every streamed token.
export function useMessageAutoscroll(chatId: string, messages: Message[]) {
  const containerRef = useRef<HTMLElement>(null);
  const [showLatest, setShowLatest] = useState(false);
  const { hash, state } = useLocation();
  const locationKey = hash ? hash + (state.key ?? "") : "";
  const followLatest = useRef(!readingPositions.has(chatId));
  const openPage = () => ({
    ...messagePage(messages, hash, readingPositions.get(chatId)),
    locationKey,
  });
  const [page, setPage] = useState(openPage);
  // A second search can target this same chat. Reset the page without
  // remounting its composer or dropping pending attachments.
  if (page.locationKey !== locationKey) setPage(openPage());

  const first = Math.min(page.first, pageStart(messages));
  const end =
    page.end !== undefined && page.end < messages.length ? page.end : undefined;
  const currentPage = useRef({ first, end });
  const anchor = useRef<{ height: number; top: number } | null>(null);
  const showEarlier = () => {
    const view = containerRef.current;
    if (!view || !first || anchor.current) return;
    anchor.current = { height: view.scrollHeight, top: view.scrollTop };
    followLatest.current = false;
    setPage({ locationKey, first: pageStart(messages, first), end });
  };

  const showLater = () => {
    if (end === undefined) return;
    setPage({ locationKey, first, end: pageEnd(messages, end) });
  };

  useLayoutEffect(() => {
    currentPage.current = { first, end };
    const view = containerRef.current;
    if (view && anchor.current) {
      // Preserve the viewport when the previous page is inserted above it.
      view.scrollTop =
        anchor.current.top + view.scrollHeight - anchor.current.height;
      readingPositions.set(chatId, { first, end, top: view.scrollTop });
      anchor.current = null;
    } else if (view && followLatest.current) {
      view.scrollTop = view.scrollHeight;
    }
  }, [chatId, first, end]);

  const scrollToLatest = useCallback(() => {
    const view = containerRef.current;
    followLatest.current = true;
    readingPositions.delete(chatId);
    setShowLatest(false);
    setPage({ locationKey, first: pageStart(messages) });
    if (view) view.scrollTop = view.scrollHeight;
  }, [chatId, locationKey, messages]);

  useLayoutEffect(() => {
    const view = containerRef.current;
    const list = view?.firstElementChild;
    if (!view || !list) return;
    const savePosition = () =>
      readingPositions.set(chatId, {
        ...currentPage.current,
        top: view.scrollTop,
      });
    const remember = () => {
      const remaining = view.scrollHeight - view.clientHeight - view.scrollTop;
      followLatest.current =
        currentPage.current.end === undefined && remaining < 36;
      if (followLatest.current) readingPositions.delete(chatId);
      else savePosition();
      setShowLatest(!followLatest.current);
    };

    const match = /^message-\d+$/.test(hash) && document.getElementById(hash);
    if (match) match.scrollIntoView({ block: "center" });
    else
      view.scrollTop = readingPositions.get(chatId)?.top ?? view.scrollHeight;
    remember();
    // Opening a disclosure should keep the clicked heading under the cursor.
    const holdPosition = (event: MouseEvent) => {
      if (
        event.target instanceof Element &&
        event.target.closest(".message-details > button")
      ) {
        followLatest.current = false;
      }
    };
    view.addEventListener("click", holdPosition, true);
    const observer = new ResizeObserver(() => {
      if (followLatest.current) view.scrollTop = view.scrollHeight;
      else {
        const remaining =
          view.scrollHeight - view.clientHeight - view.scrollTop;
        if (currentPage.current.end !== undefined || remaining > 36) {
          savePosition();
          setShowLatest(true);
        } else if (remaining <= 1) {
          setShowLatest(false);
          readingPositions.delete(chatId);
        }
      }
    });
    observer.observe(view);
    observer.observe(list);
    view.addEventListener("scroll", remember, { passive: true });
    return () => {
      observer.disconnect();
      view.removeEventListener("click", holdPosition, true);
      view.removeEventListener("scroll", remember);
    };
  }, [chatId, hash, locationKey]);

  return {
    containerRef,
    scrollToLatest,
    showLatest,
    first,
    end,
    showEarlier,
    showLater,
  };
}
