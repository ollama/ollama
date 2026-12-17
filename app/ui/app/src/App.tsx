import { Activity, useEffect, useRef, type AnimationEvent } from "react";
import { Account } from "./Account";
import { Apps } from "./Apps";
import { call, windows } from "./bridge";
import { Chat } from "./Chat";
import { Drawer } from "./Drawer";
import { Find, closeFind, findOpen, findStep, openFind } from "./Find";
import { Onboarding } from "./Onboarding";
import { Settings } from "./Settings";
import {
  get,
  go,
  leaveIncognito,
  newChat,
  newIncognito,
  show,
  toggleDrawer,
  useStore,
} from "./store";
import { Icon, Pill, drag } from "./ui";
import { zoomBy, zoomed } from "./zoom";

// App lays out the window: the drawer and back and forward
// at the top left, the glass rail floating at the left, the page beside it
// (the chat, with the drawer; Apps; or Settings), and onboarding over
// them. On a Mac the page runs under the title
// bar, beside the window's buttons; on Windows it sits under a native one.
export default function App() {
  const page = useStore((s) => s.page);
  const drawer = useStore((s) => s.drawer);
  const toastText = useStore((s) => s.toast);
  const update = useStore((s) => s.app?.update);
  const onboarding = useStore((s) => s.app?.onboarding);
  const incognito = useStore(
    (s) => s.page === "chat" && !!s.open?.chat.incognito,
  );
  // The ghost that starts an incognito chat shows on a new chat, before
  // anything's said in it, not over a conversation. File > New Incognito
  // Chat and ⇧⌘N start one anywhere.
  const fresh = useStore(
    (s) =>
      s.page === "chat" &&
      !!s.open &&
      !s.open.blocks.length &&
      !s.open.chat.incognito &&
      s.open.chat.id !== s.app?.main &&
      s.ask?.chat !== s.open.chat.id,
  );
  useWindowKeys();

  return (
    <div
      className={`fixed inset-0 flex overflow-hidden transition-colors duration-300 ${incognito ? "bg-black" : ""}`}
    >
      {/* This strip is the Mac's title bar: it moves the window. */}
      {!windows && (
        <div
          className="absolute inset-x-0 top-0 z-[9] h-[calc(44px/var(--zoom,1))]"
          {...drag}
        />
      )}
      {page === "chat" && !incognito && <Toolbar />}
      {!incognito && <Rail />}
      {incognito && <IncognitoBar />}
      {/* The chat stays as it was while Apps or Settings shows. An
          incognito chat sits in a black frame, with nothing else. */}
      <Activity mode={page === "chat" ? "visible" : "hidden"}>
        <section
          onAnimationEnd={settle}
          className={`relative flex min-w-0 flex-1 ${incognito ? "mx-1.5 mt-[calc(38px/var(--zoom,1))] mb-1.5 overflow-hidden rounded-[12px] bg-page" : ""}`}
        >
          <Drawer open={drawer && !incognito} />
          <Chat />
        </section>
      </Activity>
      {page === "apps" && <Apps />}
      {page === "settings" && <Settings />}
      {!incognito && (update || fresh) && (
        <div className="title-row absolute right-3 z-10 flex items-center gap-2">
          {update && (
            <Pill primary onClick={() => call("app.update")}>
              Restart to update
            </Pill>
          )}
          {fresh && (
            <button
              type="button"
              title={`Incognito chat (${windows ? "Ctrl+Shift+N" : "⇧⌘N"})`}
              aria-label="Incognito chat"
              onClick={newIncognito}
              className="grid size-7 place-items-center rounded-[7px] text-text2 hover:bg-hover"
            >
              <Icon name="ghost" size={15} />
            </button>
          )}
        </div>
      )}
      {onboarding && <Onboarding />}
      <Find />
      {toastText && (
        <p
          role="status"
          className="fixed bottom-6 left-1/2 z-[70] m-0 max-w-[calc(100vw-48px)] -translate-x-1/2 animate-rise rounded-full bg-ink px-4 py-2 text-[13px] text-page"
        >
          {toastText}
        </p>
      )}
    </div>
  );
}

// IncognitoBar is the top of the black frame around an incognito chat,
// after Claude's: a ghost and "Incognito" in the middle, and a close button
// that goes back to the chat before. The bar still moves the window.
function IncognitoBar() {
  return (
    <div className="pointer-events-none absolute inset-x-0 top-0 z-10 flex h-[calc(38px/var(--zoom,1))] animate-fade items-center justify-center gap-1.5 text-[13px] font-medium text-white/90">
      <Icon name="ghost" size={13} />
      Incognito
      <button
        type="button"
        title="Leave incognito"
        aria-label="Leave incognito"
        onClick={leaveIncognito}
        className="pointer-events-auto absolute top-1/2 right-2.5 grid size-6 -translate-y-1/2 place-items-center rounded-md text-white/70 hover:bg-white/15 hover:text-white"
      >
        <Icon name="xmark" size={10.5} weight="semibold" />
      </button>
    </div>
  );
}

// settle keeps what has arrived in the chat from arriving again: the
// browser starts an element's animation over each time it shows, as the
// chat does coming back from another page. What plays on hover can play
// again.
const arrivals = new Set(["arrive", "rise", "grow", "fade", "pop"]);
function settle(e: AnimationEvent<HTMLElement>) {
  if (arrivals.has(e.animationName)) {
    (e.target as HTMLElement).style.animation = "none";
  }
}

// useWindowKeys gives the window a Mac app's keys and mouse (Ctrl in place
// of ⌘ on Windows):
//
//   ⌘N starts a chat, ⇧⌘N an incognito one, ⌘, opens Settings, ⌘[ and
//   ⌘] go back and forward, ⌃⌘S shows or hides the drawer, ⌘F finds in
//   the page, ⌘G and ⇧⌘G step through what it found, ⌘E finds what's
//   selected, and ⌘+, ⌘- and ⌘0 make the page bigger, smaller, or its
//   usual size.
//
// Escape clears the drawer's search, then closes find. As in a Mac app,
// only text that can be read or edited has a context menu. Over
// onboarding, the top of the window still moves it, as a title bar does.
function useWindowKeys() {
  useEffect(() => {
    const keys = (e: KeyboardEvent) => {
      const mod = windows ? e.ctrlKey : e.metaKey;
      if (e.key === "Escape") {
        const t = e.target as HTMLInputElement;
        if (t.type === "search" && t.value) return;
        if (findOpen()) closeFind();
        return;
      }
      if (!mod || e.altKey || get().app?.onboarding) return;
      const combo =
        (e.shiftKey ? "shift+" : "") +
        (!windows && e.ctrlKey ? "ctrl+" : "") +
        e.key.toLowerCase();
      const run: Record<string, () => void> = {
        n: newChat,
        ",": () => show("settings"),
        "[": () => go(-1),
        "]": () => go(1),
        f: () => openFind(),
        g: () => findStep(1),
        "shift+g": () => findStep(-1),
        e: () => openFind(String(window.getSelection()).trim()),
        "shift+n": newIncognito,
        "=": () => zoomBy(1),
        "+": () => zoomBy(1),
        "shift++": () => zoomBy(1),
        "-": () => zoomBy(-1),
        "0": () => zoomBy(0),
        [windows ? "shift+s" : "ctrl+s"]: toggleDrawer,
      };
      const f = run[combo];
      if (!f) return;
      e.preventDefault();
      f();
    };
    const menu = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest?.("textarea, input, select, .select-text, .md")) return;
      if (String(window.getSelection())) return;
      e.preventDefault();
    };
    const top = (e: MouseEvent) => {
      if (windows || e.button !== 0 || e.clientY >= 44 / zoomed()) return;
      if (!(e.target as HTMLElement).matches?.("[data-backdrop]")) return;
      if (e.detail === 1) call("window.drag").catch(() => {});
      else if (e.detail === 2) call("window.zoom").catch(() => {});
    };
    window.addEventListener("keydown", keys);
    window.addEventListener("contextmenu", menu);
    window.addEventListener("mousedown", top);
    return () => {
      window.removeEventListener("keydown", keys);
      window.removeEventListener("contextmenu", menu);
      window.removeEventListener("mousedown", top);
    };
  }, []);
}

// Toolbar is the chat's: the drawer, with a dot while it's shut and another
// chat waits, and back and forward through the chats opened, as in Safari.
// On a Mac it sits beside the window's buttons.
function Toolbar() {
  const drawer = useStore((s) => s.drawer);
  const back = useStore((s) => s.at > 0);
  const forward = useStore((s) => s.at < s.trail.length - 1);
  const dot = useStore(
    (s) =>
      !s.drawer &&
      s.chats.some((c) => c.status === "waiting" && c.id !== s.open?.chat.id),
  );
  const look =
    "relative grid size-7 place-items-center rounded-[7px] text-text2 hover:enabled:bg-hover disabled:text-subtle disabled:opacity-100";
  return (
    <div className="title-row absolute left-[calc(94px/var(--zoom,1))] z-[31] flex win:left-3">
      <button
        type="button"
        title={drawer ? "Hide chats" : "Show chats"}
        aria-label={drawer ? "Hide chats" : "Show chats"}
        aria-expanded={drawer}
        onClick={toggleDrawer}
        className={look}
      >
        <Icon name="drawer" size={15} />
        {dot && (
          <span className="absolute top-[3px] right-[3px] size-[7px] rounded-full bg-blue" />
        )}
      </button>
      <button
        type="button"
        title="Back"
        aria-label="Back"
        disabled={!back}
        onClick={() => go(-1)}
        className={look}
      >
        <Icon name="chevron.left" size={15} weight="medium" />
      </button>
      <button
        type="button"
        title="Forward"
        aria-label="Forward"
        disabled={!forward}
        onClick={() => go(1)}
        className={look}
      >
        <Icon name="chevron.right" size={15} weight="medium" />
      </button>
    </div>
  );
}

const pages = [
  ["chat", "bubble.left", "Chat"],
  ["apps", "square.grid.2x2", "Apps"],
  ["settings", "", "Settings"],
] as const;

// Rail is the pages, floating in glass at the left: Chat, Apps, and the
// avatar, which opens the account menu, and is selected while Settings
// shows. Chat has a dot while a chat waits and another page shows. The
// selection is a blob that moves under the buttons (moveBlob).
function Rail() {
  const page = useStore((s) => s.page);
  const waiting = useStore(
    (s) => s.chats.some((c) => c.status === "waiting") && s.page !== "chat",
  );
  const node = useRef<HTMLDivElement>(null);
  const slot = pages.findIndex(([id]) => id === page);
  useEffect(() => {
    blob.node = node.current;
    if (slot >= 0) moveBlob(slot);
  }, [slot]);

  return (
    <nav
      aria-label="Pages"
      className="glass absolute top-0 bottom-0 left-2.5 z-30 my-auto h-fit rounded-full p-1.5"
    >
      <div className="relative flex flex-col gap-2">
        <div
          ref={node}
          className="pointer-events-none absolute top-0 left-1/2 size-11 -translate-x-1/2 rounded-full bg-glass-active"
        />
        {pages.map(([id, icon, label]) =>
          id === "settings" ? (
            <Account key={id} active={page === id} />
          ) : (
            <button
              key={id}
              type="button"
              title={label}
              aria-label={label}
              aria-current={page === id}
              onClick={() => show(id)}
              className={`relative grid size-11 place-items-center rounded-full transition-[background-color,color,transform] ${page === id ? "text-ink" : "text-text2 hover:bg-glass-hover"}`}
            >
              <Icon name={icon} size={21} />
              {id === "chat" && waiting && (
                <span className="absolute top-1.5 right-1.5 size-2.5 rounded-full bg-blue" />
              )}
            </button>
          ),
        )}
      </div>
    </nav>
  );
}

// The rail's selection blob. Its two ends each run on a spring of their
// own, as in the Mac app: the front end springs to the new button and the
// back end follows more slowly. The blob thins as it stretches, as if the
// same drop spread over a longer shape. With Reduce Motion on, it moves at
// once.
const railItem = 44;
const railGap = 8;
const spring = (response: number, damping: number) => ({
  k: ((2 * Math.PI) / response) ** 2,
  c: (4 * Math.PI * damping) / response,
  x: -1,
  v: 0,
  to: -1,
});
const blob = {
  head: spring(0.32, 0.6),
  tail: spring(0.55, 0.7),
  frame: 0,
  last: 0,
  node: null as HTMLDivElement | null,
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

function moveBlob(slot: number) {
  for (const s of [blob.head, blob.tail]) {
    if (s.to < 0 || reduceMotion.matches) {
      s.x = slot;
      s.v = 0;
    }
    s.to = slot;
  }
  drawBlob();
  if (!blob.frame) {
    blob.last = performance.now();
    blob.frame = requestAnimationFrame(stepBlob);
  }
}

function stepBlob(now: number) {
  const dt = Math.min(0.05, (now - blob.last) / 1000);
  blob.last = now;
  let moving = false;
  for (const s of [blob.head, blob.tail]) {
    for (let i = 0; i < 4; i++) {
      s.v += (-s.k * (s.x - s.to) - s.c * s.v) * (dt / 4);
      s.x += s.v * (dt / 4);
    }
    if (Math.abs(s.x - s.to) < 0.001 && Math.abs(s.v) < 0.01) {
      s.x = s.to;
      s.v = 0;
    } else {
      moving = true;
    }
  }
  drawBlob();
  blob.frame = moving ? requestAnimationFrame(stepBlob) : 0;
}

function drawBlob() {
  const node = blob.node;
  if (!node) return;
  const { head, tail } = blob;
  const length = Math.abs(head.x - tail.x) * (railItem + railGap) + railItem;
  node.style.top = Math.min(head.x, tail.x) * (railItem + railGap) + "px";
  node.style.height = length + "px";
  node.style.width = railItem * Math.sqrt(railItem / length) + "px";
}
