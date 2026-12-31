import {
  Fragment,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent,
  type RefObject,
} from "react";
import { windows } from "./bridge";
import { ChatMenu, RenameBox } from "./ChatTitle";
import { named } from "./Keys";
import { Layer, Panel, Row as Item, Rule } from "./Menu";
import { ease, useStretch } from "./motion";
import { openFind } from "./Find";
import {
  dismissUpdate,
  firstMatch,
  focusComposer,
  get,
  lastAccount,
  listed,
  openChat,
  restartToUpdate,
  saidIn,
  search as setSearch,
  show,
  signIn,
  sidebarSize,
  sizeSidebar,
  toggleSidebar,
  unread,
  updatePrompt,
  useStore,
} from "./store";
import type { Summary } from "./types";
import { Avatar, Icon, drag, useName, usePlace, lately } from "./ui";

// toolsWidth is what the sidebar's top needs from its first button on: three
// there, and two at its end.
export const toolsWidth = 158;

// few is how many chats show until the person asks for all of them.
const few = 40;

// Sidebar is the list of chats, the latest first, with the person at the
// foot, in a column at the window's left, around its buttons. The gray under
// it is the window's own. It fades where it is, so nothing of it crosses the
// window's buttons, and the chat's page slides over where it was (App). Where
// there's no room beside the chat it opens over it, solid, and goes as they
// pick, and it's quicker, so their words don't mix.
export function Sidebar() {
  const open = useStore((s) => s.sidebar);
  const update = useStore(updatePrompt);
  const chats = useStore((s) => s.chats);
  const search = useStore((s) => s.search);
  const page = useStore((s) => s.page);
  const selected = useStore((s) =>
    s.page === "chat" ? s.open?.chat.id : undefined,
  );
  const keys = useHeld();
  const list = useRef<HTMLDivElement>(null);
  const selection = useRef<HTMLDivElement>(null);
  const searched = useRef(search);
  const said = useStore((s) => s.said);
  const found = listed({ chats, search, said });
  const [all, setAll] = useState(false);
  const [old, setOld] = useState(false);
  if (!all && found.findIndex((c) => c.id === selected) >= few) setAll(true);
  const archived = search ? [] : chats.filter((c) => c.archived);
  const some = all || search ? found : found.slice(0, few);
  // A new chat has a place in the list from the start, under those pinned: the
  // one it keeps once something's said in it.
  const fresh = useStore((s) =>
    !s.search &&
    s.open &&
    !s.open.chat.incognito &&
    !s.chats.some((c) => c.id === s.open!.chat.id)
      ? s.open.chat.id
      : undefined,
  );
  const opened = useStore((s) => !!s.open);
  const pins = some.filter((c) => c.pinned).length;
  useListMotion(list, searched.current !== search);
  useStretch(selection, () =>
    list.current?.querySelector<HTMLElement>(`[data-row="${selected}"]`),
  );
  searched.current = search;

  // The open chat's row stays in view as the hotkeys go up and down the list.
  useLayoutEffect(() => {
    list.current
      ?.querySelector(`[data-row="${selected}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  // A line under the top, once it's scrolled, and over the foot while there's
  // more below, say the list goes on. Its extra pixel doesn't count.
  const edges = () => {
    const el = list.current!;
    const left = el.scrollHeight - el.clientHeight - el.scrollTop;
    el.toggleAttribute("data-above", el.scrollTop > 1);
    el.toggleAttribute("data-below", left > 2);
  };
  useLayoutEffect(edges);
  useEffect(() => {
    const sized = new ResizeObserver(edges);
    sized.observe(list.current!);
    return () => sized.disconnect();
  }, []);

  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      const t = e.target as HTMLElement;
      if (over() && !t.closest("[data-sidebar], [data-toolbar], [data-layer]"))
        toggleSidebar();
    };
    window.addEventListener("pointerdown", away);
    return () => window.removeEventListener("pointerdown", away);
  }, [open]);

  return (
    <aside
      data-sidebar
      aria-label="Sidebar"
      inert={!open}
      style={{ width: "var(--sidebar)" }}
      className={`absolute inset-y-0 left-0 z-[32] flex flex-col ease-out max-[700px]:bg-side in-[[data-over]]:border-r in-[[data-over]]:border-line2 in-[[data-over]]:bg-side in-[[data-over]]:shadow-[6px_0_24px_rgba(0,0,0,0.08)] ${open ? "transition-[opacity,translate] delay-80 duration-200 max-[700px]:delay-0 max-[700px]:duration-100" : "invisible -translate-x-3 opacity-0 transition-[opacity,translate,visibility] duration-120"}`}
    >
      <div className="relative h-[calc(var(--row)+22px)] shrink-0" {...drag}>
        <button
          type="button"
          title={`Search (${named("⌘K")})`}
          aria-label="Search"
          aria-expanded={search !== null}
          // The box keeps the cursor, so this puts it away.
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => setSearch(search === null ? "" : null)}
          className={`absolute right-[38px] bottom-2 grid size-7 place-items-center rounded-[8px] hover:bg-glass-hover hover:text-ink ${search === null ? "text-text2" : "bg-glass-hover text-ink"}`}
        >
          <Icon name="magnifyingglass" size={14} weight="medium" />
        </button>
      </div>
      <Search query={search} />
      {/* The scroll bar's room is the margin at the right, so rows are as wide
          with one as without. A pixel taller than the view, so a short list
          bounces too. */}
      <div
        ref={list}
        onScroll={edges}
        // The list and the new chat in it come at once.
        className={`${opened ? "" : "invisible"} min-h-0 flex-1 overflow-y-auto border-y border-transparent transition-[border-color] duration-150 [scrollbar-gutter:stable] data-above:border-t-line2 data-below:border-b-line2`}
      >
        <div className="relative flex min-h-[calc(100%+1px)] flex-col gap-px pt-2 pb-2 pl-2.5">
          <div
            ref={selection}
            className="pointer-events-none absolute top-0 right-0 left-2.5 rounded-[10px] bg-glass-active"
          />
          {some.map((chat, i) => (
            <Fragment key={chat.id}>
              {fresh && i === pins && <Fresh id={fresh} />}
              <Row
                chat={chat}
                shortcut={keys && i < 9 ? i + 1 : undefined}
                selected={chat.id === selected}
              />
            </Fragment>
          ))}
          {fresh && pins === some.length && <Fresh id={fresh} />}
          {some.length < found.length && (
            <button
              type="button"
              data-row="all"
              onClick={() => setAll(true)}
              className="relative flex h-8 shrink-0 items-center rounded-[10px] px-2.5 text-left text-[13.5px] text-muted hover:bg-glass-hover"
            >
              Show all
            </button>
          )}
          {archived.length > 0 && (
            <button
              type="button"
              data-row="archived"
              aria-expanded={old}
              onClick={() => setOld(!old)}
              className="relative mt-2 flex h-8 shrink-0 items-center gap-1.5 rounded-[10px] px-2.5 text-left text-[13.5px] text-muted hover:bg-glass-hover"
            >
              Archived
              <Icon
                name={old ? "chevron.down" : "chevron.right"}
                size={8.5}
                weight="semibold"
              />
            </button>
          )}
          {old &&
            archived.map((chat) => (
              <Row key={chat.id} chat={chat} selected={chat.id === selected} />
            ))}
          {search && said && found.length === 0 && !archived.length && (
            <div className="px-2.5 py-1.5 text-[13px] leading-[18px] text-muted">
              Nothing found
            </div>
          )}
        </div>
      </div>
      {update === "banner" && <UpdateBanner />}
      <div className="flex items-center gap-2 p-2.5 pt-1">
        <Account active={page !== "chat"} />
        {update && <UpdateButton />}
      </div>
      <Edge />
    </aside>
  );
}

function UpdateButton() {
  const restarting = useStore((s) => s.restarting);
  // Windows hands off to its own progress window.
  const showSpinner = restarting && !windows;
  const label = showSpinner ? "Restarting…" : "Restart to update";
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      disabled={restarting}
      onClick={restartToUpdate}
      className="mr-2 grid size-7 shrink-0 animate-fade place-items-center rounded-full bg-black text-white hover:enabled:opacity-90 dark:ring-1 dark:ring-white/20"
    >
      {showSpinner ? (
        <span className="size-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" />
      ) : (
        <Icon name="square.and.arrow.down" size={14} weight="medium" />
      )}
    </button>
  );
}

function UpdateBanner() {
  const restarting = useStore((s) => s.restarting);
  return (
    <div className="relative mx-2 mt-2 mb-1.5 shrink-0 animate-rise float rounded-[18px] p-3.5">
      <button
        type="button"
        title="Dismiss update"
        aria-label="Dismiss update"
        onClick={dismissUpdate}
        className="absolute top-3 right-2.5 grid size-6 place-items-center rounded-full text-muted hover:bg-glass-hover hover:text-ink"
      >
        <Icon name="xmark" size={10} weight="semibold" />
      </button>
      <p className="pr-5 text-[14px] leading-5 font-medium">
        Ollama is out of date
      </p>
      <p className="mt-0.5 text-[13px] leading-[18px] text-muted">
        A new version is ready to install
      </p>
      <button
        type="button"
        disabled={restarting}
        onClick={restartToUpdate}
        className="mt-3 h-7 w-full rounded-full bg-black text-[13px] font-medium text-white hover:enabled:opacity-90 dark:ring-1 dark:ring-white/20"
      >
        {restarting && !windows ? "Restarting…" : "Restart to update"}
      </button>
    </div>
  );
}

// Account is the person at the sidebar's foot: their picture, or their
// initial, their name and their plan while they're signed in to ollama.com, and
// their name on this computer while they aren't. It opens a menu of Settings,
// Models and Apps, under Sign in if they can. Until the app has heard who's
// signed in, it shows as it did last, so it doesn't flicker.
function Account({ active }: { active: boolean }) {
  const account = useStore((s) => s.account) ?? lastAccount;
  const user = useStore((s) => s.app?.user);
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  usePlace(menu, () => button.current, "above start", open);
  const signedIn = account?.signedIn ?? true;
  const name = account?.signedIn ? account.name : user?.firstName || user?.name;
  const plan = account?.signedIn ? account.plan : "";
  const go = (page: "settings" | "models" | "apps") => () => {
    setOpen(false);
    show(page);
  };
  return (
    <>
      <button
        ref={button}
        type="button"
        aria-label="Account"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={`flex h-9 min-w-0 flex-1 items-center gap-2 rounded-[10px] px-2.5 text-left text-[13.5px] ${active || open ? "bg-glass-active" : "hover:bg-glass-hover"}`}
      >
        {signedIn ? (
          <Avatar src={account?.avatar} name={name} size={24} />
        ) : (
          <span className="grid size-6 place-items-center text-muted">
            <Icon name="person.crop.circle" size={22} />
          </span>
        )}
        <span className="truncate">
          {name || "Account"}{" "}
          {plan && <span className="ml-0.5 text-muted capitalize">{plan}</span>}
        </span>
      </button>
      {open && (
        <Layer onClose={() => setOpen(false)}>
          <Panel ref={menu} className="w-[220px]">
            {account?.signinUrl && (
              <>
                <Item
                  icon="person"
                  label="Sign in"
                  onClick={() => {
                    setOpen(false);
                    signIn();
                  }}
                />
                <Rule />
              </>
            )}
            <Item
              icon="gearshape"
              label="Settings"
              hotkey={named("⌘,")}
              onClick={go("settings")}
            />
            <Item icon="cube" label="Models" onClick={go("models")} />
            <Item icon="square.grid.2x2" label="Apps" onClick={go("apps")} />
          </Panel>
        </Layer>
      )}
    </>
  );
}

// over says the sidebar is open over the chat, for want of room beside it.
const over = () => !!document.querySelector("[data-over]");

// pick opens a chat from the list, at what was searched for if it was found by
// that.
async function pick(chat: Summary) {
  const text = saidIn(chat) && get().search?.trim();
  if (over()) toggleSidebar();
  await openChat(chat.id);
  if (text) openFind(text);
}

// Edge is the sidebar's right edge, which the person drags to make it wider
// or narrower. Dragged far enough in, it closes; a double-click makes it its
// usual width.
function Edge() {
  const resizing = (on: boolean) =>
    document.documentElement.toggleAttribute("data-resizing", on);
  const to = (e: { clientX: number; currentTarget: Element }) =>
    e.clientX - e.currentTarget.parentElement!.getBoundingClientRect().left;
  return (
    <div
      className="absolute inset-y-0 -right-1 w-2 cursor-col-resize touch-none"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        resizing(true);
      }}
      onPointerMove={(e) => e.buttons && sizeSidebar(to(e))}
      onPointerUp={(e) => {
        resizing(false);
        if (to(e) > sidebarSize.min / 2) return;
        sizeSidebar(sidebarSize.usual);
        toggleSidebar();
      }}
      onDoubleClick={() => sizeSidebar(sidebarSize.usual)}
    />
  );
}

// press does something as the button goes down, as a Mac's lists select,
// rather than as it comes up, or by the keyboard.
const press = (act: () => void) => ({
  onMouseDown: (e: MouseEvent) => {
    if (e.button === 0 && !e.ctrlKey) act();
  },
  onClick: (e: MouseEvent) => {
    if (e.detail === 0) act();
  },
});

// Search is the box that searches the list, which its button or ⌘K opens over
// it. Return opens the first chat found, and Escape, or leaving it empty, puts
// it away.
function Search({ query }: { query: string | null }) {
  const box = useRef<HTMLInputElement>(null);
  const on = query !== null;
  useLayoutEffect(() => {
    if (on) box.current!.focus();
    else box.current!.blur();
  }, [on]);
  return (
    <div
      inert={!on}
      className={`grid shrink-0 transition-[grid-template-rows,opacity] duration-200 ease-pane ${on ? "grid-rows-[1fr]" : "grid-rows-[0fr] opacity-0"}`}
    >
      <div className="min-h-0 overflow-hidden">
        <label className="mx-2.5 mb-2 flex h-8 shrink-0 items-center gap-2 rounded-full bg-glass-hover px-3 text-muted focus-within:bg-glass-active">
          <Icon name="magnifyingglass" size={12.5} />
          <input
            ref={box}
            type="search"
            value={query ?? ""}
            onChange={(e) => setSearch(e.target.value)}
            onFocus={() => !on && setSearch("")}
            onBlur={() => !query?.trim() && on && setSearch(null)}
            onKeyDown={async (e) => {
              if (e.key === "Escape") {
                setSearch(null);
                focusComposer();
              }
              if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                e.preventDefault();
                const first = await firstMatch();
                if (first) pick(first);
              }
            }}
            placeholder="Search"
            aria-label="Search chats"
            autoComplete="off"
            spellCheck={false}
            className="min-w-0 flex-1 bg-transparent text-[13.5px] text-ink outline-none placeholder:text-muted [&::-webkit-search-cancel-button]:appearance-none"
          />
        </label>
      </div>
    </div>
  );
}

// Fresh is the new chat's row, until something's said in it.
function Fresh({ id }: { id: string }) {
  return (
    <button
      type="button"
      data-row={id}
      onClick={() => show("chat")}
      className="relative flex h-8 w-full shrink-0 scroll-my-2 items-center rounded-[10px] px-2.5 text-left text-[13.5px] leading-[18px]"
    >
      New chat
    </button>
  );
}

// Row is one chat, on one line: its name, a gray dot while it works, an
// orange one while it waits for the person, a blue one once it's finished
// while they were elsewhere, a pin if it's pinned, and its menu, by its … button, or where it's right-clicked. What it's doing
// shows with its name on hover, and when it's found by what was said in it,
// the line that says it is under its name.
function Row({
  chat,
  shortcut,
  selected,
}: {
  chat: Summary;
  shortcut?: number;
  selected: boolean;
}) {
  const fresh = useStore((s) => unread(chat, s));
  const found = useStore((s) => !!s.search);
  const said = useStore((s) => saidIn(chat, s));
  const name = useName(chat);
  const [menu, setMenu] = useState<null | "button" | { x: number; y: number }>(
    null,
  );
  const [naming, setNaming] = useState(false);
  const more = useRef<HTMLButtonElement>(null);
  if (naming) {
    return (
      <RenameBox
        chat={chat}
        onDone={() => setNaming(false)}
        className="relative h-8 shrink-0 px-[9px] text-[13.5px]"
      />
    );
  }
  const working = chat.status === "working";
  const waiting = chat.status === "waiting";
  const dot = working
    ? "bg-subtle"
    : waiting
      ? "bg-orange"
      : fresh && "bg-blue";
  const mark = chat.pinned ? "pin" : "";
  // Chats found may have the same name, so each says when it was, or that it's
  // archived.
  const which = found && (chat.archived ? "Archived" : lately(chat.updated));
  const note = chat.note ?? "";
  const line = working
    ? note || "Working"
    : waiting && note
      ? `Wants to ${note[0].toLowerCase()}${note.slice(1)}`
      : fresh && note;
  return (
    <div
      data-row={chat.id}
      className="group relative shrink-0 scroll-my-2"
      onContextMenu={(e) => {
        e.preventDefault();
        setMenu({ x: e.clientX, y: e.clientY });
      }}
    >
      <button
        type="button"
        title={line ? `${name.text}\n${line}` : name.text}
        aria-current={selected}
        {...press(() => pick(chat))}
        className={`flex w-full items-center gap-2 rounded-[10px] ${said ? "h-[46px]" : "h-8"} px-2.5 text-left group-hover:pr-8 ${selected ? "" : "group-hover:bg-glass-hover"} ${menu && !selected ? "bg-glass-hover" : ""}`}
      >
        <span className="min-w-0 flex-1 truncate text-[13.5px] leading-[18px]">
          <span onAnimationEnd={name.onAnimationEnd} className={name.sweep}>
            {name.text}
          </span>
          {said && (
            <span className="block truncate text-[12px] leading-[16px] font-normal text-muted">
              <Match text={said} />
            </span>
          )}
        </span>
        {(shortcut || which || dot || mark) && (
          <span
            className={`grid h-[18px] shrink-0 place-items-center text-[11.5px] text-muted tabular-nums group-hover:opacity-0 ${menu ? "opacity-0" : ""}`}
          >
            {shortcut ? (
              `${windows ? "Ctrl+" : "⌘"}${shortcut}`
            ) : which ? (
              which
            ) : dot ? (
              <span className={`block size-[7px] rounded-full ${dot}`} />
            ) : (
              <Icon name={mark} size={11} />
            )}
          </span>
        )}
      </button>
      <button
        ref={more}
        type="button"
        title="More"
        aria-label={`More for ${chat.title}`}
        onClick={() => setMenu(menu ? null : "button")}
        className={`absolute top-1/2 right-1 grid size-6 -translate-y-1/2 place-items-center rounded-full text-muted group-hover:opacity-100 hover:bg-glass-active hover:text-ink ${menu === "button" ? "bg-glass-active text-ink opacity-100" : "opacity-0"}`}
      >
        <Icon name="ellipsis" size={13} />
      </button>
      {menu && (
        <ChatMenu
          chat={chat}
          button={more}
          at={typeof menu === "object" ? menu : undefined}
          onRename={() => setNaming(true)}
          onClose={() => setMenu(null)}
        />
      )}
    </div>
  );
}

// Match is a line where what's searched for was said, from a word or so before
// it, as there's little room.
function Match({ text }: { text: string }) {
  const q = useStore((s) => s.search?.trim() ?? "");
  const at = text.toLowerCase().indexOf(q.toLowerCase());
  if (!q || at < 0) return text;
  const from = at > 12 ? text.lastIndexOf(" ", at - 5) + 1 : 0;
  return (
    <>
      {from > 0 && "…"}
      {text.slice(from, at)}
      <span className="font-medium text-ink">
        {text.slice(at, at + q.length)}
      </span>
      {text.slice(at + q.length)}
    </>
  );
}

// useHeld says whether ⌘ (Ctrl on Windows) is held by itself for a moment,
// which is when the rows say their keys.
function useHeld() {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    const key = windows ? "Control" : "Meta";
    let timer = 0;
    const drop = () => {
      clearTimeout(timer);
      setHeld(false);
    };
    const down = (e: KeyboardEvent) => {
      if (e.repeat) return;
      drop();
      if (e.key === key) timer = window.setTimeout(() => setHeld(true), 400);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", drop);
    window.addEventListener("blur", drop);
    return () => {
      drop();
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", drop);
      window.removeEventListener("blur", drop);
    };
  }, []);
  return held;
}

// useListMotion moves the rows as the list changes, as a Mac's lists do: a new
// chat springs in where it lands, and a row that moves, as a chat that changes
// goes to the top or the rows under a deleted one close up, slides to its new
// place. Rows don't move while the list is searched, or with Reduce Motion on.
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
    if (!was || quiet || reduceMotion.matches) return;
    const [pane, arrive] = [ease("pane"), ease("arrive")];
    rows.forEach((row) => {
      const id = row.dataset.row!;
      const before = was.get(id);
      if (before === undefined) {
        row.animate(
          [
            { opacity: 0, transform: "scale(0.96)" },
            { opacity: 1, transform: "none" },
          ],
          { duration: 320, easing: arrive },
        );
      } else if (before !== now.get(id)) {
        row.animate(
          [
            { transform: `translateY(${before - now.get(id)!}px)` },
            { transform: "none" },
          ],
          { duration: 320, easing: pane },
        );
      }
    });
  });
}
