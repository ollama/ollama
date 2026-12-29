import { Confirmation } from "./ui/confirmation";
import { useRenameChat } from "@/hooks/useRenameChat";
import { useDeleteChat } from "@/hooks/useDeleteChat";
import { getChat } from "@/api";
import { Link } from "@tanstack/react-router";
import { memo, useState, useRef, useEffect, useCallback, useMemo } from "react";
import type { ChatInfo } from "@/gotypes";
import { chatTitle, editableChatTitle } from "@/lib/chatHistory";
import {
  organizeHistory,
  assignmentLabel,
  historyPage,
} from "@/lib/historyView";
import type { HistoryController } from "@/hooks/useHistoryView";
import { readDraft } from "@/lib/chatSession";
import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import {
  ChevronRightIcon,
  EllipsisHorizontalIcon,
  FolderIcon,
  PencilIcon,
  StarIcon,
  TrashIcon,
} from "@heroicons/react/24/outline";

const CHAT_BATCH_SIZE = 24;

function openActions(row: HTMLElement) {
  const button = row.querySelector<HTMLButtonElement>("[data-actions]");
  if (!button || button.getAttribute("aria-expanded") === "true") return;
  // Headless UI opens via pointerdown or keyboard. Use the keyboard path so
  // releasing a secondary click cannot select a menu item.
  button.focus({ preventScroll: true });
  button.dispatchEvent(
    new KeyboardEvent("keydown", {
      key: "ArrowDown",
      bubbles: true,
      cancelable: true,
    }),
  );
}

// there's a hidden debug feature to copy a chat's data to the clipboard by
// holding shift and clicking this many times within this many seconds
const DEBUG_SHIFT_CLICKS_REQUIRED = 5;
const DEBUG_SHIFT_CLICK_WINDOW_MS = 7000; // 7 seconds
interface ChatSidebarProps {
  currentChatId?: string;
  isLoading: boolean;
  chats: ChatInfo[];
  history: HistoryController;
  onEdit: (chat: ChatInfo) => void;
  onFavorite: (chat: ChatInfo) => void;
}

type ChatAction = { label: string; icon: typeof StarIcon; run: () => void };

// Navigating changes the selected row. Keep the menu instances for the rest
// of the history out of that render path.
const ChatActions = memo(function ChatActions({
  chat,
  actionsFor,
}: {
  chat: ChatInfo;
  actionsFor: (chat: ChatInfo) => ChatAction[];
}) {
  return (
    <Menu>
      <MenuButton
        data-actions
        aria-label={`Actions for ${chatTitle(chat)}`}
        className="mr-1 rounded-md p-1.5 opacity-0 group-data-[active=true]:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100 hover:bg-black/5 data-open:opacity-100 dark:hover:bg-white/10"
      >
        <EllipsisHorizontalIcon className="size-4" />
      </MenuButton>
      <MenuItems
        transition
        className="action-menu w-52 [--anchor-gap:4px]"
        modal={false}
        anchor="bottom start"
      >
        {actionsFor(chat).map(({ label, icon: Icon, run }) => (
          <MenuItem key={label}>
            <button
              onClick={run}
              className={
                label === "Delete" ? "text-red-600 dark:text-red-400" : ""
              }
            >
              <Icon />
              {label}
            </button>
          </MenuItem>
        ))}
      </MenuItems>
    </Menu>
  );
});

export function ChatSidebar({
  currentChatId,
  chats,
  history,
  onEdit,
  isLoading,
  onFavorite,
}: ChatSidebarProps) {
  const renameMutation = useRenameChat();
  const deleteMutation = useDeleteChat();
  const [editingChatId, setEditingChatId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const [shiftClicks, setShiftClicks] = useState<Record<string, number[]>>({});
  const [copiedChatId, setCopiedChatId] = useState<string | null>(null);
  const [rowLimit, setRowLimit] = useState(CHAT_BATCH_SIZE);
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const scrollRef = useRef<HTMLDivElement>(null);
  const sentinelRef = useRef<HTMLDivElement>(null);

  const [error, setError] = useState<string>();
  const originalTitle = useRef("");
  const startEditing = useCallback((chat: ChatInfo) => {
    originalTitle.current = editableChatTitle(chat);
    setEditingChatId(chat.id);
    setEditValue(originalTitle.current);
  }, []);

  const saveRename = useCallback(async () => {
    if (
      !editingChatId ||
      !editValue.trim() ||
      editValue === originalTitle.current
    ) {
      setEditingChatId(null);
      return;
    }

    const newTitle = editValue.trim();
    const chatId = editingChatId;

    // Exit edit mode immediately to prevent flash
    setEditingChatId(null);
    setEditValue("");

    try {
      await renameMutation.mutateAsync({
        chatId: chatId,
        title: newTitle,
      });
    } catch {
      setError("Couldn’t rename chat.");
    }
  }, [editingChatId, editValue, renameMutation]);

  useEffect(() => {
    if (editingChatId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingChatId]);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (
        inputRef.current &&
        !inputRef.current.contains(event.target as Node)
      ) {
        saveRename();
      }
    };

    if (editingChatId) {
      document.addEventListener("mousedown", handleClickOutside);
      return () => {
        document.removeEventListener("mousedown", handleClickOutside);
      };
    }
  }, [editingChatId, editValue, saveRename]);

  const { data: organization, filters, names } = history;
  const chatGroups = useMemo(
    () => organizeHistory(chats, organization, filters),
    [chats, organization, filters],
  );
  useEffect(() => {
    setRowLimit(CHAT_BATCH_SIZE);
    setCollapsed(new Set());
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [filters, organization.groupBy]);

  const { page: visibleGroups, hasMore: hasMoreChats } = useMemo(
    () => historyPage(chatGroups, collapsed, rowLimit),
    [chatGroups, collapsed, rowLimit],
  );
  const canCollapse =
    organization.groupBy === "category" || organization.groupBy === "status";

  useEffect(() => {
    if (!hasMoreChats) return;
    const root = scrollRef.current;
    const sentinel = sentinelRef.current;
    if (!root || !sentinel) return;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setRowLimit(rowLimit + CHAT_BATCH_SIZE);
        }
      },
      { root, rootMargin: "0px 0px 160px" },
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [hasMoreChats, rowLimit]);

  const [toDelete, setToDelete] = useState<ChatInfo>();
  const confirmDeletion = async () => {
    if (!toDelete) return;
    setToDelete(undefined);
    try {
      await deleteMutation.mutateAsync(toDelete.id);
    } catch {
      setError("Couldn’t delete chat.");
    }
  };

  // implementation of the hidden debug feature to copy a chat's data to the clipboard
  const handleShiftClick = useCallback(
    async (e: React.MouseEvent, chatId: string) => {
      if (!e.shiftKey) return false;

      e.preventDefault();
      const now = Date.now();

      const clicks = shiftClicks[chatId] || [];
      const recentClicks = clicks.filter(
        (timestamp) => now - timestamp < DEBUG_SHIFT_CLICK_WINDOW_MS,
      );
      recentClicks.push(now);

      setShiftClicks((prev) => ({
        ...prev,
        [chatId]: recentClicks,
      }));

      if (recentClicks.length >= DEBUG_SHIFT_CLICKS_REQUIRED) {
        try {
          const chatData = await getChat(chatId, true);
          const jsonString = JSON.stringify(chatData, null, 2);
          await navigator.clipboard.writeText(jsonString);

          // visual feedback
          setCopiedChatId(chatId);
          setTimeout(() => setCopiedChatId(null), 2000);

          setShiftClicks((prev) => ({
            ...prev,
            [chatId]: [],
          }));
        } catch (error) {
          console.error("Failed to copy chat data:", error);
        }
      }

      return true;
    },
    [shiftClicks],
  );

  const actionsFor = useCallback(
    (chat: ChatInfo) => [
      {
        label: chat.favorite ? "Remove from favorites" : "Add to favorites",
        icon: StarIcon,
        run: () => onFavorite(chat),
      },
      {
        label: "Rename",
        icon: PencilIcon,
        run: () => startEditing(chat),
      },
      ...(history.ready
        ? [
            {
              label: "Category & status…",
              icon: FolderIcon,
              run: () => onEdit(chat),
            },
          ]
        : []),
      { label: "Delete", icon: TrashIcon, run: () => setToDelete(chat) },
    ],
    [history.ready, onEdit, onFavorite, startEditing],
  );

  return (
    <div
      ref={scrollRef}
      aria-busy={isLoading || undefined}
      className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain px-3 pb-2"
    >
      {toDelete && (
        <Confirmation
          title="Delete chat?"
          accept="Delete"
          destructive
          onCancel={() => setToDelete(undefined)}
          onConfirm={confirmDeletion}
        >
          <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-300 [overflow-wrap:anywhere]">
            “{chatTitle(toDelete)}” and its messages will be removed from this
            device. This can’t be undone.
          </p>
        </Confirmation>
      )}
      {error && (
        <button
          className="px-2 text-sm text-red-500"
          onClick={() => setError(undefined)}
        >
          {error} Dismiss
        </button>
      )}
      {!isLoading && !chats.length && (
        <p className="px-2.5 py-3 text-[13px] leading-5 text-neutral-500 dark:text-neutral-400">
          Your chats will appear here.
        </p>
      )}
      {!isLoading && !!chats.length && !chatGroups.length && (
        <div className="px-2.5 py-3 text-[13px] text-neutral-500 dark:text-neutral-400">
          No matching chats.{" "}
          <button className="underline" onClick={() => history.setFilters({})}>
            Clear filters
          </button>
        </div>
      )}
      {visibleGroups.map((group) => (
        <section key={group.key}>
          <h2 className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            {canCollapse ? (
              <button
                type="button"
                className="history-group flex h-7 w-full items-center gap-1.5 rounded-md px-2.5 hover:bg-neutral-500/10"
                aria-expanded={!group.closed}
                onClick={() =>
                  setCollapsed((previous) => {
                    const next = new Set(previous);
                    if (next.has(group.key)) next.delete(group.key);
                    else next.add(group.key);
                    return next;
                  })
                }
              >
                <ChevronRightIcon className="size-3 shrink-0" />
                {organization.groupBy === "category" && (
                  <FolderIcon className="size-3.5 shrink-0" />
                )}
                <span className="truncate" title={group.name}>
                  {group.name}
                </span>
                <span className="ml-auto tabular-nums">{group.count}</span>
              </button>
            ) : (
              <span className="block truncate px-2.5 pt-1.5 pb-1">
                {group.name}
              </span>
            )}
          </h2>
          {group.chats.map((chat) => {
            const title = chatTitle(chat);
            const assignment = organization.assignments[chat.id];
            const details =
              assignment &&
              assignmentLabel(
                {
                  categoryId:
                    organization.groupBy === "category"
                      ? 0
                      : assignment.categoryId,
                  status:
                    organization.groupBy === "status" ? "" : assignment.status,
                },
                names,
              );
            return (
              <div
                key={chat.id}
                className="history-row allow-context-menu group flex items-center rounded-lg text-[13px] hover:bg-black/5 data-[active=true]:bg-black/[.07] dark:hover:bg-white/[.06] dark:data-[active=true]:bg-white/10"
                data-active={chat.id === currentChatId}
                onContextMenu={async (event) => {
                  if (editingChatId === chat.id) return;
                  if (!window.menu) {
                    event.preventDefault();
                    openActions(event.currentTarget);
                    return;
                  }
                  const actions = actionsFor(chat);
                  const action = await window.menu(
                    actions.map(({ label }) => ({ label, enabled: true })),
                  );
                  actions.find(({ label }) => label === action)?.run();
                }}
              >
                {editingChatId === chat.id ? (
                  <input
                    ref={inputRef}
                    aria-label="Chat title"
                    autoCorrect="off"
                    maxLength={256}
                    autoCapitalize="off"
                    value={editValue}
                    onChange={(event) => setEditValue(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.nativeEvent.isComposing) return;
                      if (event.key === "Enter" || event.key === "Tab")
                        void saveRename();
                      if (event.key === "Escape") setEditingChatId(null);
                    }}
                    className="h-9 w-full rounded-lg bg-white px-2.5 outline-blue-500 dark:bg-neutral-800"
                  />
                ) : (
                  <>
                    <Link
                      to="/c/$chatId"
                      params={{ chatId: chat.id }}
                      title={details ? title + " · " + details : title}
                      className="flex min-h-9 py-1 min-w-0 flex-1 items-center gap-2 pl-2.5 text-neutral-700 aria-[current=page]:font-medium dark:text-neutral-300"
                      onKeyDown={(event) => {
                        if (event.key === "F2") {
                          event.preventDefault();
                          startEditing(chat);
                        }
                      }}
                      onClick={(event) => void handleShiftClick(event, chat.id)}
                      draggable={false}
                    >
                      {chat.favorite && (
                        <StarIcon className="size-3.5 shrink-0 fill-amber-400 text-amber-500" />
                      )}
                      {chat.id !== currentChatId && readDraft(chat.id) && (
                        <span className="text-xs text-blue-600 dark:text-blue-400">
                          Draft
                        </span>
                      )}
                      <span className="min-w-0">
                        <span className="block truncate">{title}</span>
                        {details && (
                          <span className="block truncate text-xs font-normal text-neutral-500 dark:text-neutral-400">
                            {details}
                          </span>
                        )}
                      </span>
                      {copiedChatId === chat.id && (
                        <span className="text-xs text-green-600 dark:text-green-400">
                          Copied!
                        </span>
                      )}
                    </Link>
                    <ChatActions chat={chat} actionsFor={actionsFor} />
                  </>
                )}
              </div>
            );
          })}
        </section>
      ))}
      {hasMoreChats && (
        <div ref={sentinelRef} aria-hidden="true" className="h-px" />
      )}
    </div>
  );
}
