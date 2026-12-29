import { Link } from "@/components/ui/link";
import { ChatIcon } from "@/components/ChatIcon";
import {
  PhotoIcon,
  CircleStackIcon,
  Cog6ToothIcon,
  MagnifyingGlassIcon,
  RectangleGroupIcon,
  StarIcon,
} from "@heroicons/react/24/outline";
import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import type { ChatInfo } from "@/gotypes";
import { setChatFavorite } from "@/api";
import { isWindowsPlatform } from "@/lib/platform";
import { navigation } from "@/lib/chatSession";
import { chatTitle, OpenChatSearch, patchChatInfo } from "@/lib/chatHistory";
import { useChats } from "@/hooks/useChats";
import { WindowToolbar } from "./layout/WindowToolbar";
import { SidebarLayout } from "./layout/layout";
import { AccountMenu } from "./AccountMenu";
import { ChatSidebar } from "./ChatSidebar";
import { ChatSearch } from "./ChatSearch";
import { useHistoryView } from "@/hooks/useHistoryView";
import { HistoryControls } from "./history/HistoryControls";
import { CategoriesDialog, EditChatDialog } from "./history/HistoryDialogs";

import { transfersFor } from "@/lib/modelTransfers";

type AppSection = "apps" | "chat" | "settings" | "models" | "studio";

function ModelLibraryLink() {
  const queue = transfersFor(useQueryClient());
  const count = useSyncExternalStore(queue.subscribe, queue.count);
  return (
    <Link to="/models" className="sidebar-item" draggable={false}>
      <CircleStackIcon className="size-[18px]" /> Models
      {count > 0 && (
        <span
          className="ml-auto bg-neutral-500/15 rounded-full px-2 py-0.5 text-xs tabular-nums"
          aria-label={count + " pending downloads"}
        >
          {count}
        </span>
      )}
    </Link>
  );
}

export function AppLayout({
  current,
  chatId,
  children,
}: React.PropsWithChildren<{ current: AppSection; chatId?: string }>) {
  // A background WKWebView can suspend a first-frame fade before it paints.
  const view = chatId ?? current;
  const [initialView] = useState(() =>
    navigation.index < 0 ? view : undefined,
  );
  const [searchOpen, setSearchOpen] = useState(false);
  const showSearch = () => setSearchOpen(true);
  const { data, isLoading, error, refetch } = useChats();
  const chats = data?.chatInfos ?? [];
  const history = useHistoryView();
  const [editing, setEditing] = useState<ChatInfo>();
  const [categoriesOpen, setCategoriesOpen] = useState(false);
  const active = chats.find((chat) => chat.id === chatId);
  const queryClient = useQueryClient();
  const favorite = useMutation({
    mutationFn: setChatFavorite,
    onSuccess: (_, { id, favorite }) => {
      patchChatInfo(queryClient, id, { favorite });
    },
  });
  const { mutate, isPending } = favorite;
  const toggleFavorite = useCallback(
    (chat: ChatInfo) => {
      if (!isPending) mutate({ id: chat.id, favorite: !chat.favorite });
    },
    [mutate, isPending],
  );

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key.toLowerCase() === "k" &&
        !event.isComposing
      ) {
        event.preventDefault();
        showSearch();
      }
    };
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, []);

  const title =
    current === "chat"
      ? active
        ? chatTitle(active)
        : "Ollama"
      : {
          models: "Models",
          studio: "Studio",
          apps: "Apps",
          settings: "Settings",
        }[current];
  const windows = isWindowsPlatform();
  return (
    <OpenChatSearch.Provider value={showSearch}>
      <SidebarLayout
        title={title}
        sidebarWidth={history.data.width}
        onResize={
          history.ready ? (width) => history.update({ width }) : undefined
        }
        onEditTitle={
          active && history.ready ? () => setEditing(active) : undefined
        }
        toolbar={<WindowToolbar chatId={chatId} />}
        onSearch={showSearch}
        actions={
          active && (
            <button
              className="icon-button favorite-button"
              disabled={favorite.isPending}
              aria-pressed={active.favorite}
              title={
                active.favorite ? "Remove from favorites" : "Add to favorites"
              }
              onClick={() => toggleFavorite(active)}
            >
              <StarIcon
                className={`size-5 ${active.favorite ? "fill-amber-400 text-amber-500" : "text-neutral-500 dark:text-neutral-400"}`}
              />
            </button>
          )
        }
        sidebar={
          <nav
            className="flex min-h-0 flex-1 flex-col select-none"
            aria-label="Ollama"
          >
            <div className="sidebar-start space-y-1 px-3 pb-3 pt-1">
              <Link
                to="/c/$chatId"
                params={{ chatId: "new" }}
                mask={{ to: "/" }}
                className="sidebar-item new-chat"
                draggable={false}
              >
                <ChatIcon className="size-[18px]" /> New chat
                {!windows && <kbd className="ml-auto">⌘ N</kbd>}
              </Link>
              <button
                className="sidebar-item"
                onClick={showSearch}
                data-open-search
              >
                <MagnifyingGlassIcon className="size-[18px]" /> Search chats
                <kbd className="ml-auto">{windows ? "Ctrl K" : "⌘ K"}</kbd>
              </button>
            </div>
            <HistoryControls
              history={history}
              onManage={() => setCategoriesOpen(true)}
            />
            {error ? (
              <button
                className="m-4 text-sm text-red-500"
                onClick={() => void refetch()}
              >
                Couldn’t load chats. Retry
              </button>
            ) : (
              <ChatSidebar
                currentChatId={chatId}
                history={history}
                onEdit={setEditing}
                chats={chats}
                isLoading={isLoading}
                onFavorite={toggleFavorite}
              />
            )}
            <div className="sidebar-destinations mt-auto mx-3 flex flex-col gap-0.5 border-t border-neutral-200 py-2.5 dark:border-white/10">
              <Link to="/studio" className="sidebar-item" draggable={false}>
                <PhotoIcon className="size-[18px]" /> Studio
              </Link>
              <ModelLibraryLink />
              <Link to="/connect" className="sidebar-item" draggable={false}>
                <RectangleGroupIcon className="size-[18px]" /> Apps
              </Link>
              <Link to="/settings" className="sidebar-item" draggable={false}>
                <Cog6ToothIcon className="size-[18px]" /> Settings
              </Link>
            </div>
            <AccountMenu />
          </nav>
        }
      >
        {favorite.isError && (
          <button
            className="px-4 py-2 text-sm text-red-500"
            onClick={favorite.reset}
          >
            Couldn’t update favorites. Dismiss
          </button>
        )}
        <div
          className="workspace-view flex min-h-0 flex-1 flex-col"
          key={view}
          data-initial={view === initialView ? "" : undefined}
        >
          {children}
        </div>
      </SidebarLayout>
      {editing && (
        <EditChatDialog
          history={history.data}
          chat={editing}
          onClose={() => setEditing(undefined)}
        />
      )}
      {categoriesOpen && (
        <CategoriesDialog
          history={history.data}
          onClose={() => setCategoriesOpen(false)}
        />
      )}
      {searchOpen && (
        <ChatSearch
          history={history.data}
          chats={chats}
          onClose={() => setSearchOpen(false)}
        />
      )}
    </OpenChatSearch.Provider>
  );
}
