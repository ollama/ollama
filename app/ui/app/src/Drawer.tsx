import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { windows } from "./bridge";
import { Layer, Panel, Row as MenuRow } from "./Menu";
import { newChat, openChat, remove, rename, unread, useStore } from "./store";
import type { Summary } from "./types";
import { Llama } from "./icons";
import { Icon, Spinner, useFit } from "./ui";

// Drawer is the chats beside the rail, as in Muse: a search with a button
// that starts a chat; the main chat, which carries on for as long as the
// app's used, as Ollama, with what it's about now; and under a line, the
// side chats, each a topic kept apart from it, the latest first. None of
// it says "chat": the main one stands apart as Messages shows a person. A
// chat working or waiting for the person says so with its mark, and one
// that finished while they were elsewhere has a dot until it's opened. All
// of it scrolls, under the top. It slides open and shut, and its rows move
// as the list changes (useListMotion).
export function Drawer({ open }: { open: boolean }) {
  const chats = useStore((s) => s.chats);
  const main = useStore((s) => s.app?.main);
  const openID = useStore((s) => s.open?.chat.id);
  const [query, setQuery] = useState("");
  const [scrolled, setScrolled] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  const searched = useRef(query);
  useListMotion(list, searched.current !== query);
  searched.current = query;

  const q = query.trim().toLowerCase();
  const side = chats.filter(
    (c) => c.id !== main && (!q || c.title.toLowerCase().includes(q)),
  );
  const mainChat = chats.find((c) => c.id === main);

  return (
    <aside
      aria-label="Chats"
      inert={!open}
      className={`shrink-0 overflow-hidden bg-page transition-[width] duration-[540ms] ease-pane ${open ? "w-[340px]" : "w-0"}`}
    >
      <div
        ref={list}
        onScroll={(e) => setScrolled(e.currentTarget.scrollTop > 1)}
        className={`relative flex h-full w-[340px] flex-col overflow-y-auto pr-3 pl-[84px] transition-opacity duration-300 ${open ? "" : "opacity-0"}`}
      >
        <div
          data-scrolled={scrolled || undefined}
          className="drawer-shade sticky top-0 z-[1] bg-page pt-[52px] pb-2.5"
        >
          <div className="flex items-center gap-1">
            <label className="flex h-8 min-w-0 flex-1 items-center gap-[7px] rounded-full border border-line2 bg-page px-3 text-muted transition focus-within:border-blue focus-within:shadow-[0_0_0_3px_rgba(37,99,235,0.15)]">
              <Icon name="magnifyingglass" size={13} />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search"
                aria-label="Search chats"
                autoComplete="off"
                spellCheck={false}
                className="min-w-0 flex-1 bg-transparent text-[13.5px] text-ink outline-none [&::-webkit-search-cancel-button]:appearance-none"
              />
            </label>
            <button
              type="button"
              title={`New conversation (${windows ? "Ctrl+N" : "⌘N"})`}
              aria-label="New conversation"
              onClick={() => newChat()}
              className="grid size-8 shrink-0 place-items-center rounded-full text-muted hover:bg-glass-hover hover:text-ink"
            >
              <Icon name="square.and.pencil" size={15} />
            </button>
          </div>
        </div>
        <div className="flex flex-col gap-px pb-6">
          {!q && main && (
            <MainRow id={main} chat={mainChat} selected={openID === main} />
          )}
          {!q && main && side.length > 0 && (
            <div data-row="section:side" className="mx-3 my-2 h-px bg-line" />
          )}
          {side.map((c) => (
            <Row key={c.id} chat={c} selected={c.id === openID} />
          ))}
          {q && side.length === 0 && (
            <div className="px-3 py-1.5 text-[13px] text-muted">
              Nothing found
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}

// MainRow is the main chat, at the top of the list, as Messages shows a
// person: Ollama's llama, its name, and what the chat's about now, which
// its model names after each reply. It can't be renamed or deleted, and
// before anything's said in it, it isn't listed by Go.
function MainRow({
  id,
  chat,
  selected,
}: {
  id: string;
  chat?: Summary;
  selected: boolean;
}) {
  const fresh = useStore((s) => !!chat && unread(chat, s));
  const topic =
    chat?.title && chat.title !== "New chat" ? chat.title : "Say hello";
  return (
    <button
      type="button"
      data-row="main"
      title={topic}
      onClick={() => openChat(id)}
      className={`flex w-full items-center gap-3 rounded-[12px] px-2 py-2 text-left hover:bg-glass-hover ${selected ? "bg-glass-active hover:bg-glass-active" : ""}`}
    >
      <span className="grid size-9 shrink-0 place-items-center rounded-full bg-bubble text-ink">
        <Llama size={22} />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <span
          className={`text-[14px] leading-5 ${fresh ? "font-semibold" : "font-medium"}`}
        >
          Ollama
        </span>
        <span className="truncate text-[13px] leading-[18px] text-muted">
          {topic}
        </span>
      </span>
      {chat && (
        <span className="grid h-5 w-3 shrink-0 place-items-center">
          <Mark chat={chat} fresh={fresh} />
        </span>
      )}
    </button>
  );
}

// Row is one side chat: its mark and title, and a menu to rename or
// delete it, by its … button, or where it's right-clicked.
function Row({ chat, selected }: { chat: Summary; selected: boolean }) {
  const fresh = useStore((s) => unread(chat, s));
  const [menu, setMenu] = useState<null | "button" | { x: number; y: number }>(
    null,
  );
  const at = typeof menu === "object" ? menu : null;
  const [editing, setEditing] = useState(false);
  const menuBox = useRef<HTMLDivElement>(null);
  const more = useRef<HTMLButtonElement>(null);
  const point = useRef<HTMLSpanElement>(null);
  useFit(menuBox, () => (at ? point.current : more.current), [
    "bottom span-right",
    "top span-right",
  ]);

  if (editing) {
    return (
      <input
        autoFocus
        defaultValue={chat.title}
        aria-label="Side chat's name"
        onBlur={() => setEditing(false)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setEditing(false);
          if (e.key === "Enter") {
            const t = e.currentTarget.value.trim();
            if (t && t !== chat.title) rename(chat.id, t);
            setEditing(false);
          }
        }}
        className="rounded-[10px] border border-blue bg-page px-3 py-[7px] text-[14px] outline-none"
      />
    );
  }

  return (
    <div
      data-row={chat.id}
      className="group relative"
      onContextMenu={(e) => {
        e.preventDefault();
        setMenu({ x: e.clientX, y: e.clientY });
      }}
    >
      <button
        type="button"
        title={chat.title}
        onClick={() => openChat(chat.id)}
        className={`flex w-full items-start gap-2.5 rounded-[10px] px-3 py-2 text-left group-hover:bg-glass-hover group-hover:pr-[38px] ${selected ? "bg-glass-active group-hover:bg-glass-active" : ""} ${menu ? "bg-glass-hover" : ""} ${menu === "button" ? "pr-[38px]" : ""}`}
      >
        <span className="grid h-5 w-3 shrink-0 place-items-center">
          <Mark chat={chat} fresh={fresh} />
        </span>
        <span
          className={`min-w-0 flex-1 truncate text-[14px] ${fresh ? "font-semibold" : ""}`}
        >
          {chat.title}
        </span>
      </button>
      <button
        ref={more}
        type="button"
        title="More"
        aria-label={`More for ${chat.title}`}
        onClick={() => setMenu(menu ? null : "button")}
        className={`absolute top-1.5 right-1.5 grid size-[26px] place-items-center rounded-[7px] text-muted group-hover:opacity-100 hover:bg-glass-active hover:text-ink ${menu === "button" ? "bg-glass-active text-ink opacity-100 [anchor-name:--row-more]" : "opacity-0"}`}
      >
        <Icon name="ellipsis" size={13} />
      </button>
      {/* The menu floats over the window by its button, or the pointer,
          and goes above when there's no room below. */}
      {menu && (
        <Layer onClose={() => setMenu(null)}>
          {at && (
            <span
              ref={point}
              className="fixed size-0 [anchor-name:--row-point]"
              style={{ left: at.x, top: at.y }}
            />
          )}
          <Panel
            ref={menuBox}
            anchor={at ? "--row-point" : "--row-more"}
            className={`w-[200px] ${at ? "" : "my-1"}`}
          >
            <MenuRow
              icon="pencil"
              label="Rename"
              onClick={() => {
                setMenu(null);
                setEditing(true);
              }}
            />
            <MenuRow
              icon="trash"
              label="Delete"
              danger
              onClick={() => {
                setMenu(null);
                remove(chat.id);
              }}
            />
          </Panel>
        </Layer>
      )}
    </div>
  );
}

// Mark is a chat's state at the start of its row: working, waiting for
// the person, finished while they were elsewhere, or failed.
function Mark({ chat, fresh }: { chat: Summary; fresh: boolean }) {
  switch (chat.status) {
    case "working":
      return <Spinner small />;
    case "waiting":
      return (
        <span className="text-blue">
          <Icon name="hand.raised.fill" size={11} />
        </span>
      );
    case "failed":
      return (
        <span className="text-red">
          <Icon name="exclamationmark" size={11} weight="bold" />
        </span>
      );
  }
  return fresh ? <span className="size-2 rounded-full bg-blue" /> : null;
}

// useListMotion moves the drawer's rows as the list changes, as a Mac's
// lists do: the first rows to show rise in one after another, a new side
// chat springs in where it lands, and a row that moves, as a chat that
// changes goes to the top or the rows under a deleted one close up, slides
// to its new place. Rows don't move while the list is being searched, or with
// Reduce Motion on.
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

function useListMotion(list: RefObject<HTMLElement | null>, quiet: boolean) {
  const tops = useRef<Map<string, number> | null>(null);
  useLayoutEffect(() => {
    const el = list.current;
    if (!el) return;
    const rows = [...el.querySelectorAll<HTMLElement>("[data-row]")];
    if (rows.length === 0) return;
    const now = new Map(rows.map((r) => [r.dataset.row!, r.offsetTop]));
    const was = tops.current;
    tops.current = now;
    if (quiet || reduceMotion.matches) return;
    const style = getComputedStyle(el);
    const pane = style.getPropertyValue("--ease-pane") || "ease-out";
    const arrive = style.getPropertyValue("--ease-arrive") || "ease-out";
    rows.forEach((row, i) => {
      const id = row.dataset.row!;
      const before = was?.get(id);
      if (!was) {
        row.animate(
          [
            { opacity: 0, transform: "translateY(6px)" },
            { opacity: 1, transform: "none" },
          ],
          {
            duration: 320,
            delay: Math.min(i, 14) * 22,
            easing: "ease-out",
            fill: "backwards",
          },
        );
      } else if (before === undefined) {
        row.animate(
          [
            { opacity: 0, transform: "scale(0.96)" },
            { opacity: 1, transform: "none" },
          ],
          { duration: 480, easing: arrive },
        );
      } else if (before !== now.get(id)) {
        row.animate(
          [
            { transform: `translateY(${before - now.get(id)!}px)` },
            { transform: "none" },
          ],
          { duration: 540, easing: pane },
        );
      }
    });
  });
}
