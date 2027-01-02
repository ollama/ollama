import { useEffect, useRef, useState, type RefObject } from "react";
import { windows } from "./bridge";
import { hotkey } from "./hotkey";
import { Layer, Panel, Row } from "./Menu";
import { archive, exportChat, pin, remove, rename, useStore } from "./store";
import type { Summary } from "./types";
import { Icon, useName, usePlace } from "./ui";

// What's done with a chat by its name, in the list and at the top of
// the window: pin, rename, export, archive or delete it.

// ChatMenu is the menu, by button, or at a point that was right-clicked. Each
// row's letter picks it, and ⇧⌘P and ⇧⌘A are for this chat while it's open.
export function ChatMenu({
  chat,
  button,
  at,
  onRename,
  onClose,
}: {
  chat: Summary;
  button: RefObject<HTMLElement | null>;
  at?: { x: number; y: number };
  onRename(): void;
  onClose(): void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const point = useRef<HTMLSpanElement>(null);
  usePlace(box, () => (at ? point.current : button.current), "below start");
  const { pinned, archived } = chat;
  const rows = [
    {
      key: "P",
      icon: pinned ? "pin.slash" : "pin",
      label: pinned ? "Unpin" : "Pin",
      run: () => pin(chat),
    },
    { key: "R", icon: "pencil", label: "Rename", run: onRename },
    {
      key: "E",
      icon: "square.and.arrow.up",
      label: "Export",
      run: () => exportChat(chat.id),
    },
    {
      key: "A",
      icon: "archivebox",
      label: archived ? "Unarchive" : "Archive",
      run: () => archive(chat),
    },
    { key: "D", icon: "trash", label: "Delete", run: () => remove(chat.id) },
  ].filter((row) => !archived || row.key !== "P");
  useEffect(() => {
    const keys = (e: KeyboardEvent) => {
      const mod = windows ? e.ctrlKey : e.metaKey;
      const bare = !(e.metaKey || e.ctrlKey || e.altKey);
      const key = hotkey(e).toUpperCase();
      const row = rows.find((row) => row.key === key);
      if (!row || !(bare || (mod && e.shiftKey && /[PA]/.test(key)))) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      onClose();
      row.run();
    };
    window.addEventListener("keydown", keys, true);
    return () => window.removeEventListener("keydown", keys, true);
  });
  return (
    <Layer onClose={onClose}>
      {at && (
        <span
          ref={point}
          className="fixed size-0"
          style={{ left: at.x, top: at.y }}
        />
      )}
      <Panel ref={box} className="w-[200px]">
        {rows.map(({ key, icon, label, run }) => (
          <Row
            key={key}
            icon={icon}
            label={label}
            hotkey={key}
            danger={key === "D"}
            onClick={() => {
              onClose();
              run();
            }}
          />
        ))}
      </Panel>
    </Layer>
  );
}

// RenameBox is a chat's name while it's changed. Return or leaving it
// keeps what's typed, and Escape what it was.
export function RenameBox({
  chat,
  onDone,
  className,
}: {
  chat: Summary;
  onDone(): void;
  className: string;
}) {
  const keep = (title: string) => {
    if (title.trim() && title.trim() !== chat.title) rename(chat.id, title);
    onDone();
  };
  return (
    <input
      autoFocus
      data-row={chat.id}
      defaultValue={chat.title}
      aria-label="Name"
      spellCheck={false}
      onFocus={(e) => e.currentTarget.select()}
      onBlur={(e) => keep(e.currentTarget.value)}
      onKeyDown={(e) => {
        if (e.key === "Escape") keep("");
        if (e.key === "Enter") keep(e.currentTarget.value);
      }}
      className={`rounded-[8px] border border-blue bg-page text-ink outline-none ${className}`}
    />
  );
}

// ChatTitle is the open chat's name at the window's top, beside the sidebar
// or its buttons. It opens the chat's menu. The rest of the top still moves
// the window.
export function ChatTitle() {
  const chat = useStore((s) =>
    s.page === "chat" && s.open?.blocks.length && !s.open.chat.incognito
      ? s.open.chat
      : undefined,
  );
  const [menu, setMenu] = useState(false);
  const [naming, setNaming] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const name = useName(chat);
  if (!chat) return null;
  return (
    <div
      data-edge
      className="title-row pointer-events-none absolute right-[calc(var(--panel)+110px)] left-(--title) z-10 flex h-7 items-center *:pointer-events-auto in-[[data-roomy]]:right-[calc(var(--panel)+250px)]"
    >
      {naming ? (
        <RenameBox
          chat={chat}
          onDone={() => setNaming(false)}
          className="h-7 w-[280px] px-2 text-[13.5px] font-medium"
        />
      ) : (
        <button
          ref={button}
          type="button"
          title={name.text}
          aria-haspopup="menu"
          onClick={() => setMenu(true)}
          className={`flex h-7 max-w-full min-w-0 items-center gap-1.5 rounded-[8px] px-2 text-[13.5px] font-medium hover:bg-glass-hover ${menu ? "bg-glass-hover" : ""}`}
        >
          <span
            data-title
            onAnimationEnd={name.onAnimationEnd}
            className={`truncate ${name.sweep}`}
          >
            {name.text}
          </span>
          <span className="text-muted">
            <Icon name="chevron.down" size={8.5} weight="semibold" />
          </span>
        </button>
      )}
      {menu && (
        <ChatMenu
          chat={chat}
          button={button}
          onRename={() => setNaming(true)}
          onClose={() => setMenu(false)}
        />
      )}
    </div>
  );
}
