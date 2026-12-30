import {
  Activity,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type AnimationEvent,
  type ReactNode,
} from "react";
import { Apps } from "./Apps";
import { call, windows } from "./bridge";
import { Chat } from "./Chat";
import { ChatTitle } from "./ChatTitle";
import { Find, closeFind, findOpen, findStep, openFind } from "./Find";
import { Onboarding } from "./Onboarding";
import { Keys, named } from "./Keys";
import { Models } from "./Models";
import { aside } from "./motion";
import { Settings } from "./Settings";
import {
  Environment,
  Side,
  begun,
  hasPlaces,
  toggleSide,
  withPanel,
} from "./Side";
import { Sidebar, toolsWidth } from "./Sidebar";
import {
  agentMode,
  archive,
  answer,
  blank,
  get,
  go,
  leaveIncognito,
  listed,
  newChat,
  newIncognito,
  openChat,
  pickFolder,
  search,
  show,
  showThinking,
  showKeys,
  sidebarSize,
  squeeze,
  step,
  stop,
  switchMode,
  togglePanel,
  toggleSidebar,
  undo,
  unread,
  useStore,
  waiting,
  pin,
} from "./store";
import type { Summary } from "./types";
import { Icon, Pill, drag } from "./ui";
import { zoomBy, zoomed } from "./zoom";

// App lays out the window: the page fills it, as the chat, Apps or Settings,
// and what's beside it floats over it in bubbles: the sidebar at the left, and
// where a chat works and what it changed at the right. On a Mac the page runs under the title bar, beside the window's
// buttons; on Windows it sits under a native one.
export default function App() {
  const page = useStore((s) => s.page);
  const toastText = useStore((s) => s.toast);
  const canUndo = useStore((s) => !!s.undo);
  const onboarding = useStore((s) => s.app?.onboarding);
  const incognito = useStore(
    (s) => s.page === "chat" && !!s.open?.chat.incognito,
  );
  const panel = useStore((s) => !!withPanel(s));
  const wide = useStore((s) => s.wide) && panel;
  useWindowKeys();
  // What the window opens with is just there: what would slide or fade into
  // place is in it already.
  const opened = useStore((s) => !!s.open);
  useLayoutEffect(() => {
    for (const a of document.getAnimations())
      if (a.effect?.getComputedTiming().endTime !== Infinity) a.finish();
  }, [opened]);
  // On Windows the title bar is the window's own, so it's told to go black.
  useEffect(() => {
    if (windows) call("window.view", { incognito }).catch(() => {});
  }, [incognito]);
  // The Mac's Help menu ticks Developer Mode while it's on.
  const developer = useStore((s) => !!s.app?.prefs.developer);
  useEffect(() => {
    if (!windows) call("window.view", { developer }).catch(() => {});
  }, [developer]);

  return (
    // Going incognito, the window fades to black. Windows' title bar can't, so
    // there it's black at once, and so is leaving, where only the sidebar would
    // fade.
    <div
      className={`fixed inset-0 flex overflow-hidden ${incognito ? "bg-black" : ""} ${incognito && !windows ? "transition-colors duration-300" : ""}`}
    >
      {/* This strip is the Mac's title bar: it moves the window. It ends
          where the panel does, whose own top moves the window too. */}
      {!windows && (
        <div
          className="absolute top-0 right-(--panel) left-0 z-[9] h-(--bar)"
          {...drag}
        />
      )}
      {incognito ? (
        <IncognitoBar />
      ) : (
        <>
          <Sidebar />
          <Toolbar />
          <ChatTitle />
          <Corner />
        </>
      )}
      {/* The chat stays as it was while Apps or Settings shows. An
          incognito chat sits in a black frame, with nothing else. */}
      <main
        data-incognito={incognito || undefined}
        className={`@container relative isolate flex min-w-0 flex-1 ${incognito ? "mx-1.5 mt-[calc(var(--row)+22px)] mb-1.5 overflow-hidden rounded-[12px] bg-page" : ""}`}
      >
        {/* The page's white, from where the sidebar ends, with the line
            between them. It slides as the sidebar opens and closes, and its
            shadow fills what's right of it then. */}
        {!incognito && (
          <div
            data-edge
            className="absolute inset-y-0 right-0 left-[calc(var(--edge,0px)-1px)] -z-1 border-l border-line2 bg-page shadow-[480px_0_var(--color-page)]"
          />
        )}
        <Activity mode={page === "chat" ? "visible" : "hidden"}>
          <section
            onAnimationEnd={settle}
            className={`relative flex min-w-0 flex-1 ${opened ? "" : "invisible"}`}
          >
            {/* With no room for both, the panel is in the chat's place. */}
            <div
              data-chat
              className={`flex min-w-0 flex-1 ${wide ? "hidden" : ""} ${panel ? "@max-[780px]:hidden" : ""}`}
            >
              <Chat />
            </div>
            <Side />
          </section>
        </Activity>
        {page === "models" && <Models />}
        {page === "apps" && <Apps />}
        {page === "settings" && <Settings />}
      </main>
      <Room />
      {onboarding && <Onboarding />}
      <Find />
      <Keys />
      {/* It shows over the middle of the chat, in line with the message box. */}
      {toastText && (
        <div
          data-beside
          className="beside pointer-events-none fixed top-3 right-(--panel) left-0 z-[70] flex justify-center"
        >
          <p
            role="status"
            className="toast pointer-events-auto m-0 flex animate-rise items-center gap-3 rounded-full px-4 py-2 text-[13px]"
          >
            {toastText}
            {canUndo && (
              <button type="button" onClick={undo} className="font-semibold">
                Undo
              </button>
            )}
          </p>
        </div>
      )}
    </div>
  );
}

// IncognitoBar is the top of the black frame around an incognito chat: a
// ghost and "Incognito" in the middle, and a close button
// that goes back to the chat before. The bar still moves the window.
function IncognitoBar() {
  return (
    <div
      data-corner
      className="pointer-events-none absolute inset-x-0 top-0 z-10 flex h-[calc(2*var(--row))] animate-fade items-center justify-center gap-1.5 text-[13px] font-medium text-white/90"
    >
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

// onChat does something to the chat that shows, if it's one the list has.
function onChat(f: (chat: Summary) => void) {
  const { page, open } = get();
  if (page === "chat" && open?.blocks.length && !open.chat.incognito)
    f(open.chat);
}

// useWindowKeys gives the window a Mac app's keys and mouse (Ctrl in place
// of ⌘ on Windows). Keys.tsx lists the keys for the person; ⌃⌘S, ⌘G, ⇧⌘G,
// ⌘E, ⌘+, ⌘- and ⌘0 also do what they do in other Mac apps. ⌃T, for thinking,
// is with Control on a Mac too.
//
// Escape closes what's open, or else declines the call that waits, or stops
// the reply. As in a Mac app, only text that can be read or edited has a
// context menu. Over onboarding, the top of the window still moves it, as a
// title bar does.
function useWindowKeys() {
  useEffect(() => {
    const keys = (e: KeyboardEvent) => {
      const mod = windows ? e.ctrlKey : e.metaKey;
      const t = e.target as HTMLInputElement;
      if (e.key === "Escape") {
        if (e.defaultPrevented || document.querySelector("[data-layer]"))
          return;
        if (t.type === "search" && t.value) return;
        if (findOpen()) return closeFind();
        if (t.tagName === "INPUT") return;
        const { open, page } = get();
        if (page !== "chat") return go(-1);
        if (!open) return;
        if (waiting()) answer(false);
        else if (open.chat.status === "working") stop(open.chat.id);
        return;
      }
      if (
        e.key === "Tab" &&
        e.shiftKey &&
        t.id === "composer" &&
        agentMode(get())
      ) {
        e.preventDefault();
        return switchMode();
      }
      if (get().app?.onboarding) return;
      if (
        e.key.toLowerCase() === "t" &&
        e.ctrlKey &&
        !(e.metaKey || e.altKey || e.shiftKey)
      ) {
        e.preventDefault();
        if (!e.repeat) showThinking(!get().thinking);
        return;
      }
      if (!mod) return;
      // ⌥ changes the letter a key types, so it's told by the key.
      if (e.altKey) {
        if (e.code !== "KeyB" || !agentMode(get())) return;
        e.preventDefault();
        return toggleSide();
      }
      const combo =
        (e.shiftKey ? "shift+" : "") +
        (!windows && e.ctrlKey ? "ctrl+" : "") +
        e.key.toLowerCase();
      const run: Record<string, () => void> = {
        n: newChat,
        ",": () => show("settings"),
        "[": () => go(-1),
        "]": () => go(1),
        "shift+[": () => step(-1),
        "shift+{": () => step(-1),
        "shift+]": () => step(1),
        "shift+}": () => step(1),
        f: () => openFind(),
        g: () => findStep(1),
        "shift+g": () => findStep(-1),
        e: () => openFind(String(window.getSelection()).trim()),
        "shift+n": newIncognito,
        "shift+p": () => onChat(pin),
        "shift+a": () => onChat(archive),
        "=": () => zoomBy(1),
        "+": () => zoomBy(1),
        "shift++": () => zoomBy(1),
        "-": () => zoomBy(-1),
        "0": () => zoomBy(0),
        [windows ? "shift+s" : "ctrl+s"]: toggleSidebar,
        b: toggleSidebar,
        k: () => search(""),
        ...(agentMode(get()) && {
          o: () => {
            const { open, page } = get();
            if (open && page === "chat" && blank()) pickFolder(open.chat.id);
          },
          "shift+d": () => togglePanel(),
        }),
        "shift+m": () =>
          document
            .querySelector<HTMLElement>("form [aria-label=Model]")
            ?.click(),
        // Holding them doesn't allow the next call too.
        enter: () => !e.repeat && answer(true),
        "shift+enter": () => !e.repeat && answer(true, true),
        "/": () => showKeys(!get().keys),
      };
      const nth = /^[1-9]$/.test(combo) && listed()[Number(combo) - 1];
      const f = nth ? () => openChat(nth.id) : run[combo];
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
      if (windows || e.button !== 0 || e.clientY >= 24 / zoomed() + 26) return;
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

// Corner is the window's top right: an update to install, in a new chat the
// ghost that makes it incognito, and once it's begun, where it works.
function Corner() {
  const update = useStore((s) => s.app?.update);
  const fresh = useStore((s) => s.page === "chat" && blank(s));
  // The update is checked first, which can take a while, and stops the window on
  // a Mac, so it says so before.
  const [restarting, setRestarting] = useState(false);
  useEffect(() => {
    if (!restarting) return;
    const start = setTimeout(() => call("app.update").catch(() => {}), 50);
    // It didn't work.
    const back = setTimeout(() => setRestarting(false), 60_000);
    return () => [start, back].forEach(clearTimeout);
  }, [restarting]);
  return (
    <div
      data-corner
      className="absolute top-1.5 right-[calc(var(--panel)+8px)] z-10 flex items-start gap-2"
    >
      {update && (
        <Pill
          primary
          className="mt-0.5"
          disabled={restarting}
          onClick={() => setRestarting(true)}
        >
          {restarting ? "Restarting…" : "Restart to update"}
        </Pill>
      )}
      {fresh && (
        <button
          type="button"
          title={`Incognito chat (${named("⇧⌘N")})`}
          aria-label="Incognito chat"
          onClick={newIncognito}
          className="mt-1 mr-2 grid size-7 animate-fade place-items-center rounded-[8px] text-text2 hover:bg-glass-hover hover:text-ink"
        >
          <Icon name="ghost" size={15} />
        </button>
      )}
      <Environment />
    </div>
  );
}

// Toolbar is beside the window's buttons: the sidebar's, with a dot while it's
// closed and another chat wants the person, then back and forward. A new chat
// is at the sidebar's end, and beside these while it's closed.
function Toolbar() {
  const sidebar = useStore((s) => s.sidebar);
  const dot = useStore((s) => {
    const others = s.sidebar
      ? []
      : s.chats.filter((c) => !(s.page === "chat" && c.id === s.open?.chat.id));
    if (others.some((c) => c.status === "waiting")) return "bg-orange";
    return others.some((c) => unread(c, s)) ? "bg-blue" : "";
  });
  const back = useStore(
    (s) => s.at > (s.open?.chat.incognito ? -1 : 0) || s.page !== "chat",
  );
  const forward = useStore((s) => s.at < s.trail.length - 1);
  return (
    <div data-toolbar>
      <div className="title-row absolute left-(--tools) z-[33] flex">
        <Tool
          icon="sidebar"
          label={sidebar ? "Hide sidebar" : "Show sidebar"}
          hotkey="⌘B"
          onClick={toggleSidebar}
        >
          {dot && (
            <span
              className={`absolute top-[3px] right-[3px] size-[7px] animate-pop rounded-full ${dot}`}
            />
          )}
        </Tool>
        <Tool
          icon="chevron.left"
          label="Back"
          hotkey="⌘["
          disabled={!back}
          onClick={() => go(-1)}
        />
        <Tool
          icon="chevron.right"
          label="Forward"
          hotkey="⌘]"
          disabled={!forward}
          onClick={() => go(1)}
        />
      </div>
      <div data-edge className="title-row absolute left-(--new) z-[33]">
        <Tool icon="plus" label="New chat" hotkey="⌘N" onClick={newChat} />
      </div>
    </div>
  );
}

function Tool({
  icon,
  label,
  hotkey,
  disabled,
  onClick,
  children,
}: {
  icon: string;
  label: string;
  hotkey: string;
  disabled?: boolean;
  onClick(): void;
  children?: ReactNode;
}) {
  return (
    <button
      type="button"
      title={`${label} (${named(hotkey)})`}
      aria-label={label}
      disabled={disabled}
      onClick={onClick}
      className="relative grid size-7 place-items-center rounded-[8px] text-text2 hover:enabled:bg-glass-hover hover:enabled:text-ink disabled:opacity-30"
    >
      <Icon name={icon} size={icon === "sidebar" ? 15 : 14} weight="medium" />
      {children}
    </button>
  );
}

// Room keeps what's in the middle of the window clear of what floats beside
// it: in the middle of what the sidebar leaves, and out from under the chat's
// environment. --edge is where the sidebar ends, --left and --right are how
// much is taken beside the chat, and --panel is how wide the panel is.
// --tools, --new and --title are where the sidebar's button, the one for a new
// chat, and the chat's name go.
// Where the sidebar doesn't fit, it's put away, and opens over the chat
// (data-over). data-fits says the environment does, and data-roomy that it's
// open too.
const narrowest = 444;
const column = 760;
const environment = 246;
function Room() {
  const shown = useStore((s) => (s.sidebar ? s.sidebarWidth : 0));
  const beside = useStore((s) => {
    const chat = begun(s);
    return !!chat && hasPlaces(chat) && !s.panel && s.environment;
  });
  const panel = useStore((s) => (withPanel(s) ? s.panel : null));
  const wide = useStore((s) => s.wide);
  const page = useStore((s) => s.page);
  const incognito = useStore((s) => !!s.open?.chat.incognito);
  const full = useStore((s) => s.full);
  const self = useRef<HTMLElement>(null);
  const middle = useRef(0);
  // The chat's refs go while another page shows, so it's looked up. It isn't
  // there yet if the window opened on that page.
  const root = () => self.current!.parentElement!;
  const chat = () => root().querySelector("[data-chat]");
  const fit = () => {
    const el = root();
    // Beside the window's buttons, or in full screen, in line with the chats.
    const tools = full ? 14 : windows ? 16 : 88 / zoomed();
    const all = el.clientWidth;
    const width = chat()?.clientWidth ?? 0;
    const room = width || all;
    // The sidebar narrows before it covers the chat.
    const least = Math.max(sidebarSize.min, tools + toolsWidth);
    const most = room - narrowest;
    squeeze(most < least);
    const sidebar = shown && Math.max(least, Math.min(shown, most));
    const fits = sidebar <= most;
    const edge = (fits ? sidebar : 0) + 24;
    const fit = room - edge - environment >= 480;
    const roomy = beside && fit;
    const end = roomy ? environment : 24;
    const half = Math.min(column, room - edge - end) / 2;
    const at = Math.min((edge + room - 24) / 2, room - end - half);
    const bare = incognito && page === "chat";
    const set = (name: string, n: number) =>
      el.style.setProperty(name, n + "px");
    set("--tools", tools);
    if (sidebar) set("--sidebar", sidebar);
    set("--edge", edge - 24);
    set("--left", bare ? 0 : at - half);
    set("--right", bare ? 0 : room - at - half);
    set("--panel", width && !bare ? all - width : 0);
    set("--new", sidebar ? sidebar - 38 : tools + 84);
    set("--title", sidebar ? sidebar + 12 : tools + 120);
    el.toggleAttribute("data-over", !fits && sidebar > 0);
    el.toggleAttribute("data-fits", fit);
    el.toggleAttribute("data-roomy", roomy);
    el.toggleAttribute("data-covered", page === "chat" && !width);
    const was = middle.current;
    middle.current = width && at;
    return was && middle.current && was - middle.current;
  };
  // What opens or closes beside the chat slides it over. Resizing the window
  // or dragging an edge doesn't.
  useLayoutEffect(() => {
    if (document.documentElement.hasAttribute("data-resizing")) fit();
    else aside(root(), fit);
  }, [shown, beside, panel, wide, page, incognito, full]);
  const latest = useRef(fit);
  latest.current = fit;
  useLayoutEffect(() => {
    const seen = new ResizeObserver(() => latest.current());
    seen.observe(root());
    const el = chat();
    if (el) seen.observe(el);
    return () => seen.disconnect();
  }, [page]);
  return <i ref={self} hidden />;
}
