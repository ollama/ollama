import { useEffect, useSyncExternalStore } from "react";
import { call, on } from "./bridge";
import type {
  Account,
  AppList,
  AppState,
  ChatGPT,
  Claude,
  Model,
  Models,
  Ollama,
  Outgoing,
  Block,
  Event,
  Page,
  Prefs,
  Pull,
  Snapshot,
  Summary,
} from "./types";

// The page's state: what's on screen, and nothing Go doesn't already know.
// Go's events change it, and it can always be rebuilt from Go, so a reload
// needs no special case. Components read it with useStore and change it
// only through the actions below.
type State = {
  app: AppState | null;
  // account is who's signed in to ollama.com, once the app has asked, and
  // asked says it has, whether or not the answer came.
  account: Account | null;
  asked: boolean;
  // chats are the drawer's list, the latest first.
  chats: Summary[];
  // open is the chat on screen, current to open.seq.
  open: Snapshot | null;
  // page is what's beside the rail.
  page: "chat" | "apps" | "settings";
  drawer: boolean;
  // trail is the chats opened, for back and forward, and at the one open.
  trail: string[];
  at: number;
  pulls: Record<string, Pull>;
  // toast is a short message at the bottom of the window.
  toast: string;
  // seen is when each chat last changed while the person was looking at
  // it, so one that finished while they were elsewhere stands out.
  seen: Record<string, string>;
  // ask is a message held back from a model in Ollama Cloud, while its
  // chat asks whether to send it there. waiting says the person went to
  // sign in first, and sending that it's on its way.
  ask: {
    chat: string;
    model: string;
    text: string;
    title?: string;
    files?: Outgoing[];
    waiting?: boolean;
    sending?: boolean;
  } | null;
  // draft is a message to put back in the message box.
  draft: string;
  // thinking says the chat shows what a model thought, which the View menu
  // and Settings turn on and off.
  thinking: boolean;
};

const seenKey = "seen";
const thinkingKey = "thinking";
const seenBefore = localStorage.getItem(seenKey);

let state: State = {
  app: null,
  account: null,
  asked: false,
  chats: [],
  open: null,
  page: "chat",
  drawer: localStorage.getItem("drawer") !== "closed",
  trail: [],
  at: -1,
  pulls: {},
  toast: "",
  seen: JSON.parse(seenBefore || "{}"),
  ask: null,
  draft: "",
  thinking: localStorage.getItem(thinkingKey) === "shown",
};

const subscribers = new Set<() => void>();

function set(next: Partial<State>) {
  state = { ...state, ...next };
  for (const s of subscribers) s();
}

// get is the state as it is now, for what runs outside React.
export const get = () => state;

export function useStore<T>(select: (s: State) => T): T {
  return useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => select(state),
  );
}

// held keeps the events that come while a chat's snapshot is on its way,
// to apply the ones after it once it arrives.
let held: Event[] = [];

on((e) => {
  held.push(e);
  apply(e);
});

function apply(e: Event) {
  switch (e.type) {
    case "chat.changed":
      return changed(e.chat);
    case "chat.deleted":
      set({ chats: state.chats.filter((c) => c.id !== e.id) });
      if (state.open?.chat.id === e.id) openMain();
      return;
    case "chat.block": {
      // A held message, sent, takes its own place as it lands.
      const ask = state.ask;
      if (
        ask?.sending &&
        ask.chat === e.id &&
        e.block.kind === "user" &&
        e.block.text === ask.text
      ) {
        landed.add(e.block.id);
        set({ ask: null });
      }
      return edit(e.seq, e.id, (blocks) => upsert(blocks, e.block));
    }
    case "chat.text":
      return edit(e.seq, e.id, (blocks) =>
        blocks.map((b) =>
          b.id === e.block ? { ...b, text: (b.text ?? "") + e.delta } : b,
        ),
      );
    case "model.pull": {
      const { seq: _, type: __, ...pull } = e;
      if (pull.done) refresh("models").catch(() => {});
      return set({ pulls: { ...state.pulls, [e.model]: pull } });
    }
    case "app.update":
      return state.app && set({ app: { ...state.app, update: e.ready } });
    case "app.show":
      return show(e.page);
    case "view.toggle":
      if (e.name === "thinking") showThinking(!state.thinking);
      return;
  }
}

// see marks chats as seen as they are now.
function see(chats: Summary[]) {
  const seen = { ...state.seen };
  for (const c of chats) if (!c.incognito) seen[c.id] = c.updated;
  localStorage.setItem(seenKey, JSON.stringify(seen));
  set({ seen });
}

// unread says whether a chat changed since the person last looked at it,
// and has stopped, so it has something new for them.
export function unread(c: Summary, s: State = state): boolean {
  if (c.status === "working" || c.status === "waiting") return false;
  const at = s.seen[c.id];
  return !!c.status && (!at || Date.parse(c.updated) > Date.parse(at));
}

// changed takes a chat's new summary. The drawer keeps the latest first,
// and leaves out a new chat until something's said in it.
function changed(chat: Summary) {
  const open = state.open;
  const chats = state.chats.filter((c) => c.id !== chat.id);
  if (!chat.incognito && (chat.status || chat.title !== "New chat")) {
    chats.push(chat);
  }
  chats.sort((a, b) => Date.parse(b.updated) - Date.parse(a.updated));
  set({ chats });
  if (open?.chat.id === chat.id) {
    set({ open: { ...open, chat } });
    if (state.page === "chat") see([chat]);
  }
}

// landed are messages that were held in the chat and then sent: they're
// already on screen, so they don't arrive again.
export const landed = new Set<string>();

// edit changes the blocks of the open chat.
function edit(seq: number, id: string, f: (blocks: Block[]) => Block[]) {
  const open = state.open;
  if (!open || seq <= open.seq || open.chat.id !== id) return;
  set({ open: { ...open, blocks: f(open.blocks) } });
}

function upsert(blocks: Block[], block: Block): Block[] {
  return blocks.some((b) => b.id === block.id)
    ? blocks.map((b) => (b.id === block.id ? block : b))
    : [...blocks, block];
}

// showThinking shows or hides what models thought, and has the View menu
// tick it.
export function showThinking(on: boolean) {
  localStorage.setItem(thinkingKey, on ? "shown" : "hidden");
  set({ thinking: on });
  call("window.view", { thinking: on }).catch(() => {});
}

// toast shows a short message, such as what went wrong, for a moment.
let toastTimer = 0;
export function toast(message: unknown) {
  const text = message instanceof Error ? message.message : String(message);
  set({ toast: text });
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => set({ toast: "" }), 4000);
}

// Actions.

export async function boot() {
  try {
    const [app, chats] = await Promise.all([
      call<AppState>("app.state"),
      call<Summary[]>("chat.list"),
    ]);
    set({ app, chats });
    // The first time, every chat there is has been seen.
    if (seenBefore === null) see(chats);
    show(app.page || "chat");
    prefetch(app);
    call("window.view", { thinking: state.thinking }).catch(() => {});
  } catch (err) {
    toast(err);
  }
}

// What Settings and Apps show is kept here, so they open with all of it at
// once rather than filling in, and look again quietly each time. The app
// loads it as it starts.
const loaders = {
  ollama: () => call<Ollama>("ollama.get"),
  models: () => call<Models>("model.list"),
  apps: () => call<AppList>("apps.list"),
  claude: () => call<Claude>("apps.state", { app: "claude", catalog: true }),
  chatgpt: () => call<ChatGPT>("apps.state", { app: "chatgpt", catalog: true }),
};
type Kept = {
  ollama: Ollama;
  models: Models;
  apps: AppList;
  claude: Claude;
  chatgpt: ChatGPT;
};
const kept: Partial<Kept> = {};
// failed is what went wrong the last time one of them was looked at.
const failed: Partial<Record<keyof Kept, string>> = {};
const keptSubscribers = new Set<() => void>();

function keptChanged() {
  for (const s of keptSubscribers) s();
}

export function keep<K extends keyof Kept>(key: K, value: Kept[K]) {
  kept[key] = value;
  delete failed[key];
  keptChanged();
}

// refresh looks again at one of them.
export async function refresh<K extends keyof Kept>(key: K): Promise<Kept[K]> {
  try {
    const value = (await loaders[key]()) as Kept[K];
    keep(key, value);
    return value;
  } catch (err) {
    failed[key] = err instanceof Error ? err.message : String(err);
    keptChanged();
    throw err;
  }
}

// useKept is one of them as last seen, and what went wrong looking at it
// if anything did. It looks again when a page that shows it opens.
export function useKept<K extends keyof Kept>(
  key: K,
): [Kept[K] | undefined, string | undefined] {
  const subscribe = (s: () => void) => {
    keptSubscribers.add(s);
    return () => keptSubscribers.delete(s);
  };
  const value = useSyncExternalStore(subscribe, () => kept[key]);
  const error = useSyncExternalStore(subscribe, () => failed[key]);
  useEffect(() => {
    refresh(key).catch(() => {});
  }, [key]);
  return [value, error];
}

function prefetch(app: AppState) {
  const keys: (keyof Kept)[] = ["ollama", "models", "apps"];
  if (app.host.apps) keys.push("claude", "chatgpt");
  for (const key of keys) refresh(key).catch(() => {});
  refreshAccount();
}

export async function refreshState() {
  set({ app: await call<AppState>("app.state") });
}

// refreshAccount looks again at who's signed in. Signing in happens in the
// browser, so the app looks again when its window comes back.
export async function refreshAccount() {
  try {
    set({ account: await call<Account>("account"), asked: true });
  } catch {
    // The account stays as it was last seen.
    set({ asked: true });
  }
  // Back from signing in, the message held for it goes.
  if (state.ask?.waiting && state.account?.signedIn) sendAsked();
}

window.addEventListener("focus", () => refreshAccount());

// signIn opens ollama.com to sign in, in the browser; the app looks again
// when the window comes back. Without the address, Settings says how.
export function signIn(signup = false) {
  const url = state.account?.signinUrl;
  if (!url) return show("settings");
  openURL(url + (signup ? "&signup=true" : ""));
}

// openURL opens a page in the browser, as a link does.
export function openURL(url: string) {
  const a = document.createElement("a");
  a.href = url;
  a.target = "_blank";
  a.rel = "noreferrer";
  a.click();
}

export async function signOut() {
  try {
    await call("account.signout");
    await Promise.all([refreshAccount(), refreshState()]);
  } catch (err) {
    toast(err);
  }
}

// opens counts the chats opened, so a slow snapshot doesn't replace one
// asked for after it.
let opens = 0;

// openChat shows a chat. Back and forward move through the trail without
// adding to it.
export async function openChat(id: string, fromTrail = false) {
  const n = ++opens;
  held = [];
  try {
    const snap = await call<Snapshot>("chat.open", { id });
    if (n !== opens) return;
    const was = state.open?.chat;
    let { trail, at } = state;
    if (!fromTrail && trail[at] !== id && !snap.chat.incognito) {
      trail = [...trail.slice(0, at + 1), id];
      at = trail.length - 1;
    }
    set({ open: snap, page: "chat", trail, at });
    see([snap.chat]);
    for (const e of held) apply(e);
    // An incognito chat goes once another's open.
    if (was?.incognito && was.id !== id) {
      call("chat.delete", { id: was.id }).catch(() => {});
    }
  } catch (err) {
    toast(err);
  }
}

export function go(by: number) {
  const at = state.at + by;
  if (at < 0 || at >= state.trail.length) return;
  set({ at });
  openChat(state.trail[at], true);
}

// newChat opens a new side chat.
export async function newChat() {
  try {
    const chat = await call<Summary>("chat.new");
    await openChat(chat.id);
  } catch (err) {
    toast(err);
  }
}

// newIncognito opens an incognito chat: it isn't kept on this computer or
// listed, and it goes when another chat opens or the app quits.
export async function newIncognito() {
  try {
    const chat = await call<Summary>("chat.new", { incognito: true });
    await openChat(chat.id);
  } catch (err) {
    toast(err);
  }
}

// leaveIncognito goes back to the chat open before, or a new one, and the
// incognito chat goes.
export function leaveIncognito() {
  const back = state.trail[state.at];
  if (back) openChat(back, true);
  else openMain();
}

// send sends a message in the chat open, and says whether it went. A
// message for a model in Ollama Cloud waits in the chat until the person
// says to send it there, unless they've said always.
export async function send(
  text: string,
  title?: string,
  files: Outgoing[] = [],
): Promise<boolean> {
  const id = state.open?.chat.id;
  if (!id || (!text.trim() && !files.length)) return false;
  const model = state.app?.prefs.model ?? "";
  if (/(:cloud|-cloud)$/.test(model)) {
    if (askFirst() || !state.account?.signedIn) {
      set({ ask: { chat: id, model, text, title, files } });
      return true;
    }
  }
  return post(id, text, title, files);
}

// post sends a message. Files go by their path, or their data: their small
// copies are the page's.
async function post(
  id: string,
  text: string,
  title?: string,
  files: Outgoing[] = [],
) {
  try {
    await call("chat.send", {
      id,
      text,
      title,
      files: files.map(({ name, path, data }) => ({ name, path, data })),
    });
    return true;
  } catch (err) {
    toast(err);
    return false;
  }
}

// askFirst says whether a message for Ollama Cloud waits for the person's
// yes; Settings changes it.
const cloudKey = "cloud";
export const askFirst = () => localStorage.getItem(cloudKey) !== "allow";
export function setAskFirst(on: boolean) {
  if (on) localStorage.removeItem(cloudKey);
  else localStorage.setItem(cloudKey, "allow");
}

export function stop(id: string) {
  call("chat.stop", { id }).catch(toast);
}

export function approve(
  id: string,
  block: string,
  allow: boolean,
  always = false,
) {
  call("chat.approve", { id, block, allow, always }).catch(toast);
}

// rename and remove change the drawer when Go says the chat changed.
export function rename(id: string, title: string) {
  call("chat.rename", { id, title }).catch(toast);
}

export function remove(id: string) {
  call("chat.delete", { id }).catch(toast);
}

// setPrefs changes what new messages run with, and says whether it did.
export async function setPrefs(prefs: Partial<Prefs>): Promise<boolean> {
  if (!state.app) return false;
  try {
    const app = await call<AppState>("prefs.set", {
      prefs: { ...state.app.prefs, ...prefs },
    });
    set({ app });
    return true;
  } catch (err) {
    toast(err);
    return false;
  }
}

export function pull(model: string) {
  set({ pulls: { ...state.pulls, [model]: { model, completed: 0 } } });
  call("model.pull", { model }).catch(toast);
}

// pickModel uses a model picked in the model menu, one to download as it
// downloads.
export function pickModel(m: Model) {
  if (!m.cloud && !m.installed) pull(m.name);
  setPrefs({ model: m.name, effort: "" });
}

// sendAsked sends the message held back to Ollama Cloud, once the person's
// signed in; always stops the asking.
export function sendAsked(always = false) {
  const ask = state.ask;
  if (!ask) return;
  if (!state.account?.signedIn) {
    set({ ask: { ...ask, waiting: true } });
    signIn();
    return;
  }
  if (always) setAskFirst(false);
  const sending = { ...ask, waiting: false, sending: true };
  set({ ask: sending });
  post(ask.chat, ask.text, ask.title, ask.files).then((ok) => {
    if (!ok) set({ ask: null, draft: ask.text });
    else if (state.ask === sending) set({ ask: null });
  });
}

// sendHere sends the message held back to a model on this computer
// instead, which the chat then uses.
export async function sendHere(model: string) {
  const ask = state.ask;
  if (!ask) return;
  const sending = { ...ask, waiting: false, sending: true };
  set({ ask: sending });
  const ok =
    (await setPrefs({ model, effort: "" })) &&
    (await post(ask.chat, ask.text, ask.title, ask.files));
  if (!ok) set({ ask: null, draft: ask.text });
  else if (state.ask === sending) set({ ask: null });
}

// dropAsk keeps the message held back from going, and puts it back in the
// message box.
export function dropAsk() {
  const ask = state.ask;
  if (ask) set({ ask: null, draft: ask.text });
}

export function takeDraft() {
  set({ draft: "" });
}

// show shows a page: the chat, a new chat, an incognito one, Apps or
// Settings.
export function show(page: Page) {
  if (page === "apps" || page === "settings") return set({ page });
  set({ page: "chat" });
  if (page === "new") newChat();
  else if (page === "incognito") newIncognito();
  else if (!state.open) openMain();
}

// openMain opens the main chat.
export function openMain() {
  const main = state.app?.main;
  if (main) openChat(main);
  else newChat();
}

export function toggleDrawer() {
  localStorage.setItem("drawer", state.drawer ? "closed" : "open");
  set({ drawer: !state.drawer });
}
