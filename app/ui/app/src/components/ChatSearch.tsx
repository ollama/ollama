import { useEffect, useMemo, useRef, useState } from "react";
import { OverlayDialog } from "./ui/OverlayDialog";
import { DialogPanel, DialogTitle } from "@headlessui/react";
import {
  ChatBubbleLeftIcon,
  MagnifyingGlassIcon,
  StarIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import type { ChatInfo } from "@/gotypes";
import { searchMessages } from "@/api";
import {
  assignmentLabel,
  categoryNames,
  defaultHistory,
  type History,
} from "@/lib/historyView";
import {
  chatDate,
  chatTitle,
  chatExcerpt,
  filterChats,
} from "@/lib/chatHistory";

const PAGE_SIZE = 40;

export function ChatSearch({
  chats,
  history = defaultHistory,
  onClose,
}: {
  chats: ChatInfo[];
  history?: History;
  onClose: () => void;
}) {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState("");
  const [term, setTerm] = useState("");
  const [selected, setSelected] = useState(0);
  const [limit, setLimit] = useState(PAGE_SIZE);
  const search = useQuery({
    queryKey: ["message-search", term],
    queryFn: ({ signal }) => searchMessages(term, signal),
    enabled: !!term,
    retry: false,
    refetchOnWindowFocus: false,
    gcTime: 0,
  });

  const names = useMemo(() => categoryNames(history), [history]);
  const results = useMemo(
    () =>
      search.isFetching || search.isError
        ? []
        : search.data
          ? chats.filter((chat) => search.data[chat.id])
          : filterChats(chats, query, (chat) =>
              assignmentLabel(history.assignments[chat.id], names),
            ),
    [
      chats,
      query,
      history,
      names,
      search.data,
      search.isFetching,
      search.isError,
    ],
  );
  const active = Math.max(0, Math.min(selected, results.length - 1));
  const openChat = (chat: ChatInfo) => {
    const match = search.data?.[chat.id];
    onClose();
    void navigate({
      to: "/c/$chatId",
      params: { chatId: chat.id },
      hash: match ? `message-${match.index}` : "",
    });
  };

  useEffect(() => {
    listRef.current?.children[active]?.scrollIntoView({ block: "nearest" });
  }, [active, query, search.data]);

  const reset = () => {
    setSelected(0);
    setLimit(PAGE_SIZE);
    inputRef.current?.focus();
  };

  return (
    <OverlayDialog initialFocus={inputRef} onCancel={onClose}>
      {(close) => (
        <div className="fixed inset-0 flex items-start justify-center px-6 pt-[12vh]">
          <DialogPanel className="search-panel flex max-h-[75vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl bg-white text-neutral-900 shadow-xl dark:bg-neutral-800 dark:text-white">
            <DialogTitle className="sr-only">Search chats</DialogTitle>
            <div className="flex items-center gap-3 border-b border-neutral-200 px-4 py-3 dark:border-white/10">
              <MagnifyingGlassIcon className="size-5 shrink-0 text-neutral-500 dark:text-neutral-400" />
              <input
                ref={inputRef}
                className="min-w-0 flex-1 outline-none placeholder:text-neutral-500 dark:placeholder:text-neutral-400"
                aria-label="Search chats"
                placeholder="Search chats, categories or statuses"
                value={query}
                autoComplete="off"
                autoCorrect="off"
                autoCapitalize="off"
                spellCheck={false}
                role="combobox"
                aria-controls="chat-results"
                aria-expanded="true"
                aria-activedescendant={
                  results[active] ? `chat-result-${active}` : undefined
                }
                onChange={(event) => {
                  setQuery(event.target.value);
                  setTerm("");
                  reset();
                }}
                onKeyDown={(event) => {
                  if (event.nativeEvent.isComposing || search.isFetching)
                    return;
                  if (event.key === "Enter") {
                    event.preventDefault();
                    if (results[active]) openChat(results[active]);
                    else if (query.trim() && !term) setTerm(query.trim());
                  }
                  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                    event.preventDefault();
                    const next = Math.max(
                      0,
                      Math.min(
                        results.length - 1,
                        active + (event.key === "ArrowDown" ? 1 : -1),
                      ),
                    );
                    setSelected(next);
                    if (next >= limit) setLimit(limit + PAGE_SIZE);
                  }
                }}
              />
              <button
                type="button"
                className="icon-button"
                title="Close search"
                onClick={close}
              >
                <XMarkIcon className="size-5" />
              </button>
            </div>
            <div className="flex items-center justify-between gap-2 px-5 pt-4 pb-2 text-xs font-medium text-neutral-500 dark:text-neutral-400">
              <span role="status">
                {search.isFetching
                  ? "Searching messages…"
                  : !query.trim()
                    ? "Recent chats"
                    : term && !search.isError
                      ? "Matching messages"
                      : "Matching chats"}
              </span>
              {query.trim() && (
                <button
                  onMouseDown={(e) => e.preventDefault()}
                  className="rounded px-1 py-1 text-blue-600 hover:underline dark:text-blue-400"
                  onClick={() => {
                    setTerm(term ? "" : query.trim());
                    reset();
                  }}
                >
                  {term ? "Back to titles" : "Search all messages"}
                </button>
              )}
            </div>
            {search.isError && (
              <p role="alert" className="px-5 py-2 text-sm text-red-500">
                Couldn’t search messages.{" "}
                <button
                  onClick={() => void search.refetch()}
                  className="underline"
                >
                  Retry
                </button>
              </p>
            )}
            <div
              ref={listRef}
              id="chat-results"
              role="listbox"
              aria-label="Chats"
              className="min-h-0 overflow-auto px-2 pb-3"
            >
              {!search.isFetching &&
                results.slice(0, limit).map((chat, i) => {
                  const excerpt = chatExcerpt(
                    chat,
                    search.data?.[chat.id]?.excerpt,
                  );
                  const details = assignmentLabel(
                    history.assignments[chat.id],
                    names,
                  );
                  const Icon = chat.favorite ? StarIcon : ChatBubbleLeftIcon;
                  return (
                    <button
                      key={chat.id}
                      id={`chat-result-${i}`}
                      role="option"
                      aria-selected={active === i}
                      tabIndex={-1}
                      onPointerMove={() => {
                        if (i !== active) setSelected(i);
                      }}
                      onClick={() => openChat(chat)}
                      className="flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm hover:bg-neutral-100 aria-selected:bg-blue-50 dark:hover:bg-neutral-700 dark:aria-selected:bg-white/10"
                    >
                      <Icon
                        className={`size-4 shrink-0 ${chat.favorite ? "fill-amber-400 text-amber-500" : "text-neutral-500 dark:text-neutral-400"}`}
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-medium">
                          {chatTitle(chat)}
                        </span>
                        {details && (
                          <span className="block truncate text-xs text-neutral-500 dark:text-neutral-400">
                            {details}
                          </span>
                        )}
                        {excerpt && (
                          <span className="block truncate text-[13px] text-neutral-600 dark:text-neutral-400">
                            {excerpt}
                          </span>
                        )}
                      </span>
                      <span className="text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
                        {chatDate(chat.updatedAt)}
                      </span>
                    </button>
                  );
                })}
              {!search.isFetching &&
                !search.isError &&
                results.length === 0 && (
                  <p className="p-6 text-center text-sm text-neutral-500 dark:text-neutral-400">
                    {chats.length ? "No matching chats" : "No chats yet"}
                  </p>
                )}
              {results.length > limit && (
                <button
                  className="w-full p-3 text-sm"
                  onClick={() => setLimit(limit + PAGE_SIZE)}
                >
                  Show more chats
                </button>
              )}
            </div>
          </DialogPanel>
        </div>
      )}
    </OverlayDialog>
  );
}
