import { Link } from "@tanstack/react-router";
import { ChatIcon } from "@/components/ChatIcon";
import { MagnifyingGlassIcon, PencilIcon } from "@heroicons/react/24/outline";
import { useState, useEffect, type CSSProperties } from "react";
import { SidebarResize } from "./SidebarResize";

let sessionSidebarOpen: boolean | undefined;

export function SidebarLayout({
  sidebar,
  sidebarWidth,
  onResize,
  title,
  onEditTitle,
  actions,
  toolbar,
  onSearch,
  children,
}: React.PropsWithChildren<{
  sidebar: React.ReactNode;
  title: string;
  sidebarWidth?: number;
  onResize?: (size: number) => void;
  onEditTitle?: () => void;
  actions?: React.ReactNode;
  toolbar?: React.ReactNode;
  onSearch?: () => void;
}>) {
  const [compact, setCompact] = useState(
    () => typeof window === "undefined" || window.innerWidth < 820,
  );
  const [sidebarOpen, setSidebarOpen] = useState(
    () => !compact && (sessionSidebarOpen ?? true),
  );
  const [hasOpened, setHasOpened] = useState(sidebarOpen);
  const overlay = compact && sidebarOpen;
  useEffect(() => {
    const wide = window.matchMedia("(min-width: 820px)");
    const resize = () => {
      setCompact(!wide.matches);
      const open = wide.matches && (sessionSidebarOpen ?? true);
      if (open) setHasOpened(true);
      setSidebarOpen(open);
    };
    wide.addEventListener("change", resize);
    return () => wide.removeEventListener("change", resize);
  }, []);
  useEffect(() => {
    if (!overlay) return;
    const dismiss = (event: KeyboardEvent) => {
      if (
        event.key !== "Escape" ||
        event.defaultPrevented ||
        document.querySelector('[role="dialog"], [role="menu"]') ||
        (event.target instanceof Element &&
          event.target.closest("input,textarea,select"))
      )
        return;
      event.preventDefault();
      setSidebarOpen(false);
    };
    document.addEventListener("keydown", dismiss);
    return () => document.removeEventListener("keydown", dismiss);
  }, [overlay]);
  const changeSidebar = (open: boolean) => {
    if (open) setHasOpened(true);
    if (!compact) sessionSidebarOpen = open;
    setSidebarOpen(open);
  };
  const trafficLights =
    typeof window !== "undefined" && window.OLLAMA_PLATFORM === "darwin";
  const drag = {
    onDoubleClick: () => window.doubleClick?.(),
    onMouseDown: () => window.drag?.(),
  };

  return (
    <div
      style={
        sidebarWidth
          ? ({ "--sidebar-size": sidebarWidth + "px" } as CSSProperties)
          : undefined
      }
      data-sidebar={sidebarOpen ? "open" : "closed"}
      className="desktop-shell grid h-screen w-full overflow-hidden bg-white text-neutral-900 dark:bg-neutral-900 dark:text-neutral-100"
    >
      <div
        className={`window-actions absolute top-2.5 z-40 flex h-8 items-center text-neutral-700 dark:text-neutral-200 ${trafficLights ? "left-20" : "left-3"}`}
      >
        <button
          onClick={() => changeSidebar(!sidebarOpen)}
          className="window-button"
          aria-expanded={sidebarOpen}
          aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
          title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
        >
          <svg
            className="h-5 w-5 fill-current"
            viewBox="0 0 24 19"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
          >
            <path d="M7.76132 16.6344H9.58103V1.59842H7.76132V16.6344ZM4.20898 18.2316H19.124C21.6518 18.2316 23.1293 16.6963 23.1293 14.0209V4.2205C23.1293 1.54512 21.6518 0.00351715 19.124 0.00351715H4.20898C1.54336 0.00351715 0 1.54512 0 4.2205V14.0209C0 16.6963 1.54336 18.2316 4.20898 18.2316ZM4.31191 16.3184C2.79628 16.3184 1.91327 15.4434 1.91327 13.926V4.31542C1.91327 2.79979 2.79628 1.91678 4.31191 1.91678H18.8174C20.333 1.91678 21.216 2.79979 21.216 4.31542V13.926C21.216 15.4434 20.333 16.3184 18.8174 16.3184H4.31191ZM5.85116 5.50038C6.1951 5.50038 6.49217 5.20507 6.49217 4.87968C6.49217 4.54628 6.1951 4.25722 5.85116 4.25722H3.8412C3.49725 4.25722 3.20819 4.54628 3.20819 4.87968C3.20819 5.20507 3.49725 5.50038 3.8412 5.50038H5.85116ZM5.85116 8.1158C6.1951 8.1158 6.49217 7.82049 6.49217 7.4871C6.49217 7.1537 6.1951 6.8744 5.85116 6.8744H3.8412C3.49725 6.8744 3.20819 7.1537 3.20819 7.4871C3.20819 7.82049 3.49725 8.1158 3.8412 8.1158H5.85116ZM5.85116 10.725C6.1951 10.725 6.49217 10.4439 6.49217 10.1105C6.49217 9.77713 6.1951 9.48983 5.85116 9.48983H3.8412C3.49725 9.48983 3.20819 9.77713 3.20819 10.1105C3.20819 10.4439 3.49725 10.725 3.8412 10.725H5.85116Z" />
          </svg>
        </button>
        <div
          className="flex items-center"
          onClick={() => {
            if (compact) changeSidebar(false);
          }}
        >
          {toolbar}
        </div>
      </div>
      {compact && hasOpened && (
        <button
          aria-label="Close sidebar"
          className="history-shade fixed inset-0 z-20 bg-black/20"
          onClick={() => changeSidebar(false)}
          inert={!overlay}
          tabIndex={-1}
        />
      )}
      {hasOpened && (
        <aside
          id="chat-sidebar"
          inert={!sidebarOpen}
          className="history-panel z-30 flex h-full flex-col border-r border-neutral-200 bg-[#f6f7f8] dark:border-white/10 dark:bg-[#101112]"
          onClickCapture={(event) => {
            if (
              compact &&
              (event.target as HTMLElement).closest(
                "a[href], [data-open-search]",
              )
            ) {
              changeSidebar(false);
            }
          }}
        >
          <div className="h-13 shrink-0" {...drag} />
          {sidebar}
          {sidebarOpen && !compact && onResize && sidebarWidth && (
            <SidebarResize width={sidebarWidth} onChange={onResize} />
          )}
        </aside>
      )}
      <div
        inert={overlay}
        className="col-start-2 row-start-1 flex min-w-0 flex-col pt-13"
      >
        <header
          data-traffic-lights={trafficLights}
          className="desktop-header absolute inset-x-0 top-0 flex h-13 items-center gap-1 pr-4 select-none"
        >
          <div className="flex h-full min-w-0 flex-1 items-center" {...drag}>
            <h1
              className="truncate text-[15px] font-semibold tracking-tight max-[459px]:hidden"
              title={title}
            >
              {onEditTitle ? (
                <button
                  className="flex h-8 max-w-full items-center gap-2 rounded-md pr-1.5 hover:text-blue-600 dark:hover:text-blue-400"
                  title="Rename or organize chat"
                  onMouseDown={(e) => e.stopPropagation()}
                  onDoubleClick={(e) => e.stopPropagation()}
                  onClick={onEditTitle}
                >
                  <span className="truncate">{title}</span>
                  <PencilIcon className="size-4 shrink-0 text-neutral-500 dark:text-neutral-400" />
                </button>
              ) : (
                title
              )}
            </h1>
          </div>
          {onSearch && (
            <div className="header-shortcuts flex gap-1" inert={sidebarOpen}>
              <Link
                to="/c/$chatId"
                params={{ chatId: "new" }}
                title="New chat"
                aria-label="New chat"
                className="icon-button"
              >
                <ChatIcon />
              </Link>
              <button
                type="button"
                className="icon-button"
                title="Search chats"
                aria-label="Search chats"
                onClick={onSearch}
              >
                <MagnifyingGlassIcon className="size-5" />
              </button>
            </div>
          )}
          {actions}
        </header>
        {children}
      </div>
    </div>
  );
}
