import { useEffect, useState, useSyncExternalStore } from "react";
import { call, on } from "./bridge";
import { checkFileCount } from "./files";
import { hold } from "./motion";
import type {
  Found,
  Launched,
  Account,
  AppState,
  AppUpdate,
  Block,
  Event,
  LoginStatus,
  Model,
  Models,
  Ollama,
  Outgoing,
  Page,
  Prefs,
  Pull,
  Queued,
  Snapshot,
  Summary,
} from "./types";

// Draft is what's typed in a chat's message box, and the files added to it.
type Draft = { text: string; files: Outgoing[] };
const empty: Draft = { text: "", files: [] };

// The page's state: what's on screen, and nothing Go doesn't already know but what
// hasn't been sent yet. Go's events change it, and it can always be rebuilt from Go,
// so a reload needs no special case. Components read it with useStore and change it
// only through the actions below.
export type State = {
  app: AppState | null;
  dismissedUpdate: string | null;
  restarting: boolean;
  // account is who's signed in to ollama.com, once the app has asked, and
  // asked says it has, whether or not the answer came.
  account: Account | null;
  asked: boolean;
  chats: Summary[];
  // open is the chat on screen, current to open.seq.
  open: Snapshot | null;
  // A pick belongs to the chat it was made in, even before the next
  // message and while an earlier reply still uses a different model.
  picks: Partial<Record<string, Pick<Prefs, "model" | "effort">>>;
  page: "chat" | "settings" | "models" | "apps";
  // sidebar says the sidebar is open, and sidebarWidth how wide the person
  // dragged it.
  sidebar: boolean;
  sidebarWidth: number;
  // full says the window fills the screen, without its buttons.
  full: boolean;
  // environment says the card of where a chat works is open, at the right.
  // It starts closed, and stays as the person leaves it.
  environment: boolean;
  // search is what its list is searched for, or null while it isn't.
  search: string | null;
  // said is where the text was found, or null while messages are searched.
  said: Record<string, string> | null;
  // autoHere is the model on this computer that Auto was last found to work
  // with.
  autoHere: string;
  // trail is the chats opened, for back and forward, and at the one open.
  trail: string[];
  at: number;
  pulls: Record<string, Pull>;
  // updates are the models updated from each chat, by its ID, each a line in
  // it after what was said by then.
  updates: Record<string, { model: string; after?: Block }>;
  // removing are models being taken off this computer, while it can be undone.
  removing: string[];
  // skipped are the chats where the person skipped what using the web needs.
  skipped: string[];
  // toast is a short message at the bottom of the window.
  toast: string;
  // undo undoes what the toast says was done, while it offers to.
  undo: (() => Promise<unknown>) | null;
  // seen is when each chat last changed while the person was looking at
  // it, so one that finished while they were elsewhere stands out.
  seen: Record<string, string>;
  // drafts are what's in each chat's message box, by its ID. They go when the app
  // quits, and an incognito chat's when it does, which leaves null, so that nothing
  // on its way there is kept.
  drafts: Record<string, Draft | null>;
  // attaching counts batches of files still being read for each chat.
  attaching: Record<string, number>;
  // editing is the block of the message being changed, if one is.
  editing: string | null;
  // panel is what the panel beside a chat shows, or null while it's away,
  // and reply is the end of the reply whose changes it shows, or null for
  // the whole chat's. wide says it covers the chat.
  panel: "changes" | "request" | null;
  reply: string | null;
  wide: boolean;
  // keys says the list of hotkeys shows.
  keys: boolean;
  // thinking says the chat shows what a model thought, which the View menu
  // and Settings turn on and off.
  thinking: boolean;
};

const sidebarKey = "sidebar";
const sidebarWidthKey = "sidebar-width";
const environmentKey = "environment-open";
export const sidebarSize = { usual: 256, min: 240, max: 400 };
const seenKey = "seen";
const thinkingKey = "thinking";
const accountKey = "account";
const dismissedUpdateKey = "dismissed-update";
const seenBefore = localStorage.getItem(seenKey);

let state: State = {
  app: null,
  dismissedUpdate: localStorage.getItem(dismissedUpdateKey),
  restarting: false,
  account: null,
  asked: false,
  chats: [],
  open: null,
  picks: {},
  page: "chat",
  sidebar: localStorage.getItem(sidebarKey) !== "closed",
  sidebarWidth:
    Number(localStorage.getItem(sidebarWidthKey)) || sidebarSize.usual,
  full: false,
  environment: localStorage.getItem(environmentKey) === "yes",
  search: null,
  said: {},
  autoHere: "",
  trail: [],
  at: -1,
  pulls: {},
  updates: {},
  removing: [],
  skipped: [],
  toast: "",
  undo: null,
  seen: JSON.parse(seenBefore || "{}"),
  drafts: {},
  attaching: {},
  editing: null,
  panel: null,
  reply: null,
  wide: false,
  keys: false,
  thinking: localStorage.getItem(thinkingKey) !== "hidden",
};

const subscribers = new Set<() => void>();

function set(next: Partial<State>) {
  state = { ...state, ...next };
  for (const s of subscribers) s();
}

// get is the state as it is now, for what runs outside React.
export const get = () => state;

// signedOut says ollama.com said the person isn't signed in. Without Ollama
// running it can't say, which isn't the same.
export const signedOut = (s: State) =>
  !!s.account && !s.account.signedIn && !!s.account.signinUrl;

// agentMode says chats work with files and commands in a folder, with what
// goes with that: folders, Ask and Auto, and what changed.
export const agentMode = (s: State) => !!s.app?.prefs.agent;

export function useStore<T>(select: (s: State) => T): T {
  return useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => select(state),
  );
}

// missed keeps the chats' events that come while a snapshot is on its way, to
// apply the ones after it once it arrives.
let missed: Event[] | null = null;

on((e) => {
  if (e.type.startsWith("chat.")) missed?.push(e);
  apply(e);
});

function apply(e: Event) {
  switch (e.type) {
    case "chat.changed":
      return changed(e.chat);
    case "chat.deleted":
      forget(e.id);
      if (state.open?.chat.id === e.id) newChat();
      return;
    case "chat.block":
      return edit(e, (blocks) => {
        const last = blocks.at(-1);
        if (e.block.kind === "user" && last && replacing.delete(last)) {
          landed.add(`${e.id}:${e.block.id}`);
          return [...blocks.slice(0, -1), e.block];
        }
        return upsert(blocks, e.block);
      });
    case "chat.text":
      return edit(e, (blocks) =>
        blocks.map((b) =>
          b.id === e.block ? { ...b, text: (b.text ?? "") + e.delta } : b,
        ),
      );
    case "chat.output":
      return edit(e, (blocks) =>
        blocks.map((b) => (b.id === e.block ? { ...b, output: e.output } : b)),
      );
    case "chat.replaced":
      return edit(e, (blocks) => {
        // What's left of the chat is on screen already.
        for (const b of e.blocks) landed.add(`${e.id}:${b.id}`);
        // Go cuts the chat just before the message it replaces. Keep its
        // editor in place until the new message arrives.
        const held = blocks[e.blocks.length];
        if (held?.id !== state.editing) return e.blocks;
        replacing.add(held);
        return [...e.blocks, held];
      });
    case "chat.queued": {
      const open = state.open;
      if (!open || e.seq <= open.seq || open.chat.id !== e.id) return;
      set({ open: { ...open, queued: e.queued } });
      return;
    }
    case "model.pull": {
      const { seq: _, type: __, ...pull } = e;
      set({ pulls: { ...state.pulls, [e.model]: pull } });
      if (pull.done) {
        refresh("models").catch(() => {});
        refresh("here").catch(() => {});
      }
      return;
    }
    case "app.update":
      return state.app && set({ app: { ...state.app, update: e.update } });
    case "app.show":
      return show(e.page);
    case "view.toggle":
      if (e.name === "thinking") showThinking(!state.thinking);
      if (e.name === "sidebar") toggleSidebar();
      if (e.name === "changes") togglePanel();
      if (e.name === "keys") showKeys(!state.keys);
      if (e.name === "developer")
        setPrefs({ developer: !state.app?.prefs.developer });
      return;
    case "window.full":
      return set({ full: e.on });
  }
}

// Minor versions are comparable within the same major release.
function severalBehind({ current, version }: AppUpdate) {
  const parts = (v: string) =>
    /^v?(\d+)\.(\d+)\.(\d+)(?:[-+][\w.+-]+)?$/.exec(v)?.slice(1).map(Number);
  const from = parts(current);
  const to = parts(version);
  if (!from || !to || from.every((n) => n === 0)) return false;
  return to[0] === from[0] && to[1] - from[1] >= 3;
}

export function updatePrompt({ app, dismissedUpdate }: State) {
  const update = app?.update;
  if (!update) return null;
  if (dismissedUpdate !== update.version && severalBehind(update))
    return "banner";
  return "button";
}

export function dismissUpdate() {
  const version = state.app?.update?.version;
  if (!version) return;
  localStorage.setItem(dismissedUpdateKey, version);
  set({ dismissedUpdate: version });
}

// Let the page paint before the Mac stops to verify the update. If the
// app is still here a minute later, let the person try again.
export function restartToUpdate() {
  if (state.restarting || !state.app?.update) return;
  set({ restarting: true });
  const back = setTimeout(() => set({ restarting: false }), 60_000);
  setTimeout(() => {
    call("app.update").catch((err) => {
      clearTimeout(back);
      set({ restarting: false });
      toast(err);
    });
  }, 50);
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

// forget takes a deleted chat out of the list, and out of the way back.
function forget(id: string) {
  const { chats, trail, at } = state;
  set({
    chats: chats.filter((c) => c.id !== id),
    trail: trail.filter((t) => t !== id),
    at: at - trail.slice(0, at + 1).filter((t) => t === id).length,
  });
}

// changed takes a chat's new summary. The list keeps the latest first,
// and leaves out a new chat until something's said in it.
function changed(chat: Summary) {
  const open = state.open;
  const chats = state.chats.filter((c) => c.id !== chat.id);
  if (!chat.incognito && !chat.empty) chats.push(chat);
  chats.sort((a, b) => Date.parse(b.updated) - Date.parse(a.updated));
  set({ chats });
  if (open?.chat.id === chat.id) {
    set({ open: { ...open, chat } });
    if (state.page === "chat") see([chat]);
  }
}

// landed are messages that were changed, by their chat and block: they're
// already on screen, so they don't arrive again.
export const landed = new Set<string>();

// Only a message held across chat.replaced gives way to the next user
// block. A follow-up can arrive while an edit is still unsent.
const replacing = new WeakSet<Block>();

// edit changes the blocks of the open chat.
function edit(e: Event & { id: string }, f: (blocks: Block[]) => Block[]) {
  const open = state.open;
  if (!open || e.seq <= open.seq || open.chat.id !== e.id) return;
  const blocks = f(open.blocks);
  // The reply to chat.edit can come before or after the new blocks.
  // Close the editor when its message leaves the chat.
  let { editing } = state;
  if (editing && (e.type === "chat.replaced" || e.type === "chat.block")) {
    if (!blocks.some((b) => b.id === editing)) editing = null;
  }
  set({ open: { ...open, blocks }, editing });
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
  hold();
  set({ thinking: on });
  call("window.view", { thinking: on }).catch(() => {});
}

// A replacement toast ends the previous offer to undo just as a timeout does.
let toastTimer = 0;
let expire: (() => void) | undefined;
export function toast(
  message: unknown,
  undo: State["undo"] = null,
  onExpire?: () => void,
) {
  const said = message instanceof Error ? message.message : String(message);
  // Go's errors start small. A file's name stays as it is.
  const text = said.replace(/^[a-z](?=[a-z]*[ '])/, (c) => c.toUpperCase());
  clearTimeout(toastTimer);
  expire?.();
  expire = onExpire;
  set({ toast: text, undo });
  toastTimer = window.setTimeout(
    () => {
      expire = undefined;
      set({ toast: "", undo: null });
      onExpire?.();
    },
    undo ? 7000 : 4000,
  );
}

// Actions.

export async function boot() {
  try {
    const [app, chats] = await Promise.all([
      // The language tells how text from before Unicode was likely saved.
      call<AppState>("app.state", { language: navigator.language }),
      call<Summary[]>("chat.list"),
    ]);
    set({ app, chats });
    // The first time, every chat there is has been seen.
    if (seenBefore === null) see(chats);
    show(app.page || "new");
    prefetch();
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
  startup: () => call<LoginStatus | null>("startup.get"),
  models: () => call<Models>("model.list"),
  here: () => call<Model[]>("model.here"),
  apps: () => call<Launched[]>("apps.list"),
};
type Kept = {
  ollama: Ollama;
  startup: LoginStatus | null;
  models: Models;
  here: Model[];
  apps: Launched[];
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

// labelOf is what the model list calls a model, if it's there.
export const labelOf = (name: string) =>
  kept.models?.models.find((m) => m.name === name)?.label;

// refresh looks again at one of them. Those who ask while it's looking
// share what it finds.
const looking: { [K in keyof Kept]?: Promise<Kept[K]> } = {};
export function refresh<K extends keyof Kept>(key: K): Promise<Kept[K]> {
  const now = looking[key] as Promise<Kept[K]> | undefined;
  if (now) return now;
  const look = load(key).finally(() => delete looking[key]);
  (looking as Record<K, Promise<Kept[K]>>)[key] = look;
  return look;
}

async function load<K extends keyof Kept>(key: K): Promise<Kept[K]> {
  const before = kept[key];
  try {
    const value = (await loaders[key]()) as Kept[K];
    // Opening Settings refreshes it while the controls are already usable.
    // Don't put a snapshot from before an edit back over the new choices.
    if (key === "ollama" && (writing || kept[key] !== before)) {
      return kept[key] ?? value;
    }
    keep(key, value);
    // The one in use may not be the same now, as when the cloud's turned off.
    if (key === "models") refreshState().catch(() => {});
    return value;
  } catch (err) {
    if (key === "ollama" && (writing || kept[key] !== before)) throw err;
    failed[key] = err instanceof Error ? err.message : String(err);
    keptChanged();
    throw err;
  }
}

// Submit only the edited fields, in order. Only the last response can
// replace the choices shown while the requests were in flight.
let writing: Promise<Ollama> | undefined;
export async function setOllama(change: Partial<Ollama> | "reset") {
  const save = () =>
    change === "reset"
      ? call<Ollama>("ollama.reset")
      : call<Ollama>("ollama.set", { ollama: change });
  const write = writing ? writing.then(save, save) : save();
  writing = write;
  if (change !== "reset" && kept.ollama) {
    keep("ollama", { ...kept.ollama, ...change });
  }
  try {
    const saved = await write;
    if (writing === write) keep("ollama", saved);
  } catch (err) {
    if (writing === write) {
      writing = undefined;
      // A failed write can still have applied some settings.
      load("ollama").catch(() => {});
    }
    throw err;
  } finally {
    if (writing === write) writing = undefined;
    if (change === "reset") {
      // A shared read from before the reset can still see startup turned off.
      await looking.startup?.catch(() => {});
      await refresh("startup").catch(() => {});
    }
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

export async function setStartAtLogin(enabled: boolean) {
  try {
    const status = await call<LoginStatus>("startup.set", { enabled });
    // A check from when Settings opened can still have the previous value.
    await looking.startup?.catch(() => {});
    keep("startup", status);
    return status.enabled === enabled;
  } catch (err) {
    toast(err);
    refresh("startup").catch(() => {});
    return false;
  }
}

async function prefetch() {
  const keys: (keyof Kept)[] = ["ollama", "startup", "apps"];
  for (const key of keys) refresh(key).catch(() => {});
  refreshAccount();
  // Until it's up there's no telling who's signed in.
  if (await up()) refreshAccount();
}

// up waits for Ollama, which may still be starting, with the app or for a changed
// setting, and says whether it had to.
export async function up(): Promise<boolean> {
  let late = false;
  while (!(await refresh("models").catch(() => null))) {
    late = true;
    await new Promise((r) => setTimeout(r, 500));
  }
  return late;
}

// Save preferences in order. A message waits only for the pick in its own
// chat at the time it was sent.
let saving: Promise<Prefs> | undefined;
const picking = new Map<string, Promise<Prefs>>();
let changes = 0;

// The app preference supplies the default for a new chat. Each chat
// starts with its own model, including the last one used in a saved chat.
export function selection(s: State) {
  const chat = s.open?.chat;
  if (!chat) return s.app?.prefs;
  const pick = s.picks[chat.id] ?? chat;
  if (s.app?.cloudOff && isCloud(pick.model)) return s.app.prefs;
  return pick;
}

export const selectedModel = (s: State) => selection(s)?.model ?? "";

// Wait for this chat's approval change too. Sending immediately after
// choosing Ask must not start a turn under Auto.
function forMessage(id: string) {
  const choice = picking.get(id) ?? selection(state);
  const mode = changingMode.get(id);
  return mode
    ? Promise.all([choice, mode.saved]).then(([pick]) => pick)
    : choice;
}

function forgetPick(id: string) {
  picking.delete(id);
  const { [id]: _, ...picks } = state.picks;
  set({ picks });
}

export async function refreshState() {
  const n = changes;
  const app = await call<AppState>("app.state");
  if (!saving && n === changes) set({ app });
}

// lastAccount is who was signed in when the app last asked, to show until it
// hears.
export const lastAccount = JSON.parse(
  localStorage.getItem(accountKey) || "null",
) as Account | null;

// refreshAccount looks again at who's signed in. Signing in happens in the
// browser, so the app looks again when its window comes back. With the cloud
// off, that's only where the account shows.
export async function refreshAccount() {
  try {
    const look = state.page === "settings" || !!state.app?.onboarding;
    const account = await call<Account>("account", { look });
    set({ account, asked: true });
    const { signedIn, name, plan, avatar } = account;
    localStorage.setItem(
      accountKey,
      JSON.stringify({ signedIn, name, plan, avatar }),
    );
  } catch {
    // The account stays as it was last seen.
    set({ asked: true });
  }
}

// Coming back to the window, what changed in the open chat's folder is
// counted again, and the models are looked at again, as something else may
// have changed them.
window.addEventListener("focus", () => {
  refreshAccount();
  refresh("models").catch(() => {});
  if (state.page === "settings") refresh("startup").catch(() => {});
  if (state.page === "chat" && state.open?.blocks.length)
    call("chat.look", { id: state.open.chat.id }).catch(() => {});
});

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

// opens counts requests to open or create a chat, so a slow reply
// doesn't replace a chat asked for after it.
let opens = 0;

// openChat shows a chat. Back and forward move through the trail without
// adding to it.
export async function openChat(id: string, fromTrail = false) {
  const n = ++opens;
  missed = [];
  try {
    const snap = await call<Snapshot>("chat.open", { id });
    if (n !== opens) return;
    const was = state.open?.chat;
    let { trail, at } = state;
    if (!fromTrail && trail[at] !== id && !snap.chat.incognito) {
      trail = [...trail.slice(0, at + 1), id];
      at = trail.length - 1;
    }
    set({ open: snap, page: "chat", search: null, trail, at, editing: null });
    if (was?.id !== id) {
      set({ reply: null });
      if (state.panel === "request") showPanel(null);
    }
    see([snap.chat]);
    const since = missed;
    missed = null;
    for (const e of since) if (e.seq > snap.seq) apply(e);
    // An incognito chat goes once another's open.
    if (was?.incognito && was.id !== id) {
      forgetPick(was.id);
      set({ drafts: { ...state.drafts, [was.id]: null } });
      call("chat.delete", { id: was.id }).catch(() => {});
    }
  } catch (err) {
    if (n === opens) missed = null;
    toast(err);
  }
}

// go goes back or forward. Back from Settings, Models or Apps is the chat that
// was open, and from an incognito chat, which isn't in the trail, the one
// before it.
export function go(by: number) {
  if (state.page !== "chat" && by < 0) return show("chat");
  const at = by < 0 && state.open?.chat.incognito ? state.at : state.at + by;
  if (at < 0 || at >= state.trail.length) return;
  set({ at });
  openChat(state.trail[at], true);
}

// step opens the chat above or below the one open, in the list. A new chat is
// under those pinned.
export function step(by: number) {
  const chats = listed({ ...state, search: null });
  const at = chats.findIndex((c) => c.id === state.open?.chat.id);
  const pins = chats.filter((c) => c.pinned).length;
  const to = chats[at >= 0 ? at + by : by < 0 ? pins - 1 : pins];
  if (to) openChat(to.id);
}

// A late chat.new reply must not replace the chat picked since, which
// would also discard it if it's incognito.
async function openNewChat(incognito: boolean) {
  const n = ++opens;
  missed = null;
  try {
    // Go can reuse an empty chat. Let an earlier mode change finish
    // before New Chat resets that chat to Ask.
    for (const { chat, saved } of changingMode.values()) {
      if (chat.empty && !!chat.incognito === incognito) await saved;
    }
    if (n !== opens) return;
    const chat = await call<Summary>("chat.new", { incognito });
    if (n !== opens) return;
    if (!incognito) {
      // It doesn't still say a model was updated.
      const { [chat.id]: was, ...updates } = state.updates;
      if (was && state.pulls[was.model]?.done) set({ updates });
    }
    await openChat(chat.id);
  } catch (err) {
    if (n === opens) toast(err);
  }
}

// newChat opens a chat with nothing said in it yet.
export function newChat() {
  return openNewChat(false);
}

// newIncognito opens an incognito chat: it isn't kept on this computer or
// listed, and it goes when another chat opens or the app quits.
export function newIncognito() {
  return openNewChat(true);
}

// leaveIncognito goes back to the chat open before, or to a new one, and the
// incognito chat goes.
export function leaveIncognito() {
  const back = state.trail[state.at];
  if (back) openChat(back, true);
  else newChat();
}

// missing says a model runs here, and isn't downloaded yet.
export const missing = (m: Model) => !m.cloud && !m.installed;

// A message with a big file, or waiting for a model pick, takes longer.
// Keep sends in order within each chat. Until they reach Go, Stop can
// take them back here.
const sending = new Map<
  string,
  { sent: Promise<unknown>; waiting: Set<Draft> }
>();

// send sends a message in the chat open, to the model picked as it goes. One
// that couldn't be sent goes back to the chat's message box. Files go by their
// path, or their data: their small copies are the page's.
export async function send(text: string, files: Outgoing[] = []) {
  const id = state.open?.chat.id;
  if (!id || (!text.trim() && !files.length)) return;
  const choice = forMessage(id);
  const previous = sending.get(id);
  const waiting = previous?.waiting ?? new Set<Draft>();
  const message = { text, files };
  waiting.add(message);
  const sent = Promise.allSettled([previous?.sent, choice])
    .then(([, pick]) => {
      if (!waiting.delete(message)) return;
      if (pick.status === "rejected") throw pick.reason;
      const { model, effort } = pick.value ?? {};
      return call("chat.send", {
        id,
        model,
        effort,
        text,
        files: files.map(({ name, path, data }) => ({ name, path, data })),
      });
    })
    .catch((err) => {
      toast(err);
      putBack(id, [message]);
    });
  sending.set(id, { sent, waiting });
  try {
    await sent;
  } finally {
    if (sending.get(id)?.sent === sent) sending.delete(id);
  }
}

// stop stops the reply. Messages the model hadn't got to come back to the
// message box.
export async function stop(id: string) {
  const waiting = sending.get(id)?.waiting;
  if (waiting?.size) {
    const back = [...waiting];
    waiting.clear();
    putBack(id, back);
  }
  try {
    putBack(id, await call<Queued[]>("chat.stop", { id }));
  } catch (err) {
    toast(err);
  }
}

// unqueue takes back a message the model hasn't got to, to change it, or with no
// item, all of them.
export async function unqueue(id: string, item?: string) {
  try {
    putBack(id, await call<Queued[]>("chat.unqueue", { id, item }));
  } catch (err) {
    toast(err);
  }
}

// discard removes a message the model hasn't got to.
export function discard(id: string, item: string) {
  call("chat.unqueue", { id, item }).catch(toast);
}

// draftOf is what's in a chat's message box.
export const draftOf = (id = "", s: State = state): Draft =>
  s.drafts[id] ?? empty;

// draft changes what's in a chat's message box.
export function draft(id: string, to: Partial<Draft>) {
  if (state.drafts[id] === null) return;
  set({ drafts: { ...state.drafts, [id]: { ...draftOf(id), ...to } } });
}

// Take the files from the draft at send time. A paste or drop can start
// before the Send button has had a chance to update.
export function sendDraft(id: string, text: string) {
  if (state.open?.chat.id !== id || state.attaching[id]) return false;
  const { files } = draftOf(id);
  if (!text.trim() && !files.length) return false;
  draft(id, empty);
  send(text, files);
  return true;
}

// addFiles keeps a batch with the chat where it was added, even if another
// chat opens before the files have been read.
export async function addFiles(reading: Promise<Outgoing[]>) {
  const id = state.open?.chat.id;
  if (!id) return;
  const count = state.attaching[id] ?? 0;
  set({ attaching: { ...state.attaching, [id]: count + 1 } });
  try {
    const files = await reading;
    const all = [...draftOf(id).files, ...files];
    checkFileCount(all.length);
    draft(id, { files: all });
    focusComposer(id);
  } catch (err) {
    toast(err);
  } finally {
    const attaching = { ...state.attaching };
    if (--attaching[id] === 0) delete attaching[id];
    set({ attaching });
  }
}

// putBack puts messages that didn't go back in their chat's message box, ahead of
// what's typed since.
function putBack(id: string, messages: { text: string; files?: Outgoing[] }[]) {
  if (!messages?.length) return;
  const all = [...messages, draftOf(id)];
  draft(id, {
    text: all.flatMap((m) => (m.text.trim() ? m.text : [])).join("\n\n"),
    files: all.flatMap((m) => m.files ?? []),
  });
  focusComposer(id);
}

// focusComposer puts the cursor in the message box, if this chat is open.
export function focusComposer(id = state.open?.chat.id) {
  if (state.open?.chat.id === id) document.getElementById("composer")?.focus();
}

// startEditing opens a message to change it, or with null, closes it as it
// was.
export function startEditing(block: string | null) {
  set({ editing: block });
}

// editMessage changes a message, and the chat carries on from there. It says
// whether it did.
export async function editMessage(
  block: string,
  text: string,
): Promise<boolean> {
  const open = state.open;
  if (!open) return false;
  const id = open.chat.id;
  try {
    const { model, effort } = (await forMessage(id)) ?? {};
    if (open.queued?.length) putBack(id, await call("chat.unqueue", { id }));
    await call("chat.edit", { id, block, text, model, effort });
    if (state.open?.chat.id === id) set({ reply: null });
    return true;
  } catch (err) {
    toast(err);
    return false;
  }
}

// again has the reply to a message written again.
export function again(block: string) {
  // A retry, even one after signing in, would discard the unsent edit.
  if (state.editing === block)
    return toast("Send or cancel your edit before trying again");
  const b = state.open?.blocks.find((b) => b.id === block);
  if (b) editMessage(block, b.text ?? "");
}

// Compact sends the conversation to the model, just as a follow-up does.
export async function compact() {
  const id = state.open?.chat.id;
  if (!id) return;
  try {
    const { model, effort } = (await forMessage(id)) ?? {};
    await call("chat.compact", { id, model, effort });
  } catch (err) {
    toast(err);
  }
}

// commandTo stops a running command, or sends it to the background.
export async function commandTo(
  id: string,
  block: string,
  to: "stop" | "background",
) {
  try {
    await call(`command.${to}`, { id, block });
  } catch (err) {
    toast(err);
  }
}

// setFolder changes the folder a chat works in.
export async function setFolder(id: string, folder: string) {
  try {
    await call("chat.folder", { id, folder });
  } catch (err) {
    toast(err);
  }
}

// setWorktree has a new chat work in a worktree of its folder, or not.
export function setWorktree(id: string, worktree: boolean) {
  call("chat.worktree", { id, worktree }).catch(toast);
}

// pickFolder has the person choose the folder a chat works in.
export async function pickFolder(id: string) {
  try {
    const { path } = await call<{ path: string }>("folder.pick", {
      title: "Choose a folder to work in",
    });
    if (path) await setFolder(id, path);
  } catch (err) {
    toast(err);
  }
}

// reveal shows a chat's folder, or a file in it, in Finder or File
// Explorer.
export function reveal(id: string, path = "") {
  call("folder.reveal", { id, path }).catch(toast);
}

// showPanel shows something in the panel beside a chat, or with null, puts
// it away. reply is the end of the reply whose changes or request to show, or
// the message that began one.
export function showPanel(panel: State["panel"], reply: string | null = null) {
  set({ panel, reply, wide: !!panel && state.wide });
}

export function widen(wide: boolean) {
  set({ wide });
}

export function approve(
  id: string,
  block: string,
  allow: boolean,
  always = false,
) {
  if (allow && !(performance.now() - asked.get(block)! > 500)) return;
  call("chat.approve", { id, block, allow, always }).catch(toast);
}

// A call can be allowed once its card has been up for a moment, so a key or a
// click meant for what was there before doesn't allow it.
const asked = new Map<string, number>();
export function asks(block: string) {
  asked.set(block, performance.now());
  return () => void asked.delete(block);
}

// rename and remove change the list when Go says the chat changed.
export function rename(id: string, title: string) {
  call("chat.rename", { id, title }).catch(toast);
}

// pin keeps a chat at the top of the list, or lets it go.
export function pin({ id, pinned }: Summary) {
  call("chat.mark", { id, pinned: !pinned }).catch(toast);
}

// archive takes a chat out of the list, and offers it back for a moment, or
// puts one back.
export async function archive({ id, pinned, archived }: Summary) {
  const open = state.page === "chat" && state.open?.chat.id === id;
  try {
    await call("chat.mark", { id, archived: !archived });
    if (archived) return;
    if (open) newChat();
    toast("Chat archived", async () => {
      await call("chat.mark", { id, pinned });
      if (open) await openChat(id);
    });
  } catch (err) {
    toast(err);
  }
}

// exportChat saves a chat as a Markdown file, where the person says.
export async function exportChat(id: string) {
  try {
    const name = await call<string>("chat.export", { id });
    if (name) toast(`Saved ${name}`);
  } catch (err) {
    toast(err);
  }
}

// remove deletes a chat, and offers it back for a moment. Messages its model hadn't
// got to come back to the message box.
export async function remove(id: string) {
  try {
    await call("chat.delete", { id });
    toast(
      "Chat deleted",
      async () => {
        putBack(id, await call<Queued[]>("chat.restore", { id }));
        await openChat(id);
      },
      () => {
        forgetPick(id);
        void call("chat.forget", { id }).catch(() => {});
      },
    );
  } catch (err) {
    toast(err);
  }
}

export async function undo() {
  const back = state.undo;
  if (!back) return;
  clearTimeout(toastTimer);
  expire = undefined;
  set({ toast: "", undo: null });
  try {
    await back();
  } catch (err) {
    toast(err);
  }
}

// setPrefs changes what new messages run with, and says whether it did.
export function setPrefs(prefs: Partial<Prefs>) {
  return savePrefs(() => prefs);
}

async function savePrefs(
  change: () => Partial<Prefs> | Promise<Partial<Prefs>>,
  id?: string,
): Promise<boolean> {
  if (!state.app) return false;
  const save = async () => {
    const prefs = await change();
    const app = await call<AppState>("prefs.set", { prefs });
    const { model, effort } = app.prefs;
    if (id && model !== prefs.model)
      throw new Error("Couldn't switch to that model");
    if (id && picking.has(id)) {
      set({ app, picks: { ...state.picks, [id]: { model, effort } } });
    } else set({ app });
    return app.prefs;
  };
  const saved = saving ? saving.then(save, save) : save();
  saving = saved;
  if (id) picking.set(id, saved);
  try {
    await saved;
    return true;
  } catch (err) {
    toast(err);
    return false;
  } finally {
    if (id && picking.get(id) === saved) picking.delete(id);
    if (saving === saved) saving = undefined;
    changes++;
  }
}

// skipWeb puts away what using the web needs in the chat that's open, which
// goes on without the web until the person has another plan.
export function skipWeb() {
  const id = state.open?.chat.id;
  if (!id) return;
  set({ skipped: [...state.skipped, id] });
  call("chat.skipWeb", { id }).catch(toast);
}

// removeModel takes a model off this computer, once there's been time to undo it. If
// it's the one in use, another here takes its place.
export function removeModel(m: Model) {
  const back = (gone: boolean) =>
    set({
      removing: gone
        ? [...state.removing, m.name]
        : state.removing.filter((n) => n !== m.name),
    });
  back(true);
  const timer = setTimeout(async () => {
    try {
      await call("model.delete", { model: m.name });
      const next = kept.models?.models.find(
        (o) => !o.cloud && o.installed && !state.removing.includes(o.name),
      );
      if (catalogName(state.app?.prefs.model) === m.name && next)
        await setPrefs({ model: next.name, effort: "" });
    } catch (err) {
      toast(err);
    }
    await Promise.allSettled([refresh("here"), refresh("models")]);
    back(false);
  }, 7000);
  toast(`Removed ${m.name}`, async () => {
    clearTimeout(timer);
    back(false);
  });
}

export function pull(model: string) {
  set({ pulls: { ...state.pulls, [model]: { model, completed: 0 } } });
  call("model.pull", { model }).catch(toast);
}

// update downloads a model's newer version, which the chat open shows.
export function update(model: string) {
  const open = state.open;
  if (open) {
    const after = open.blocks[open.blocks.length - 1];
    set({
      updates: { ...state.updates, [open.chat.id]: { model, after } },
    });
  }
  pull(model);
}

// Only a source tag asks for cloud by name. A namespace like cloud/
// can be a perfectly ordinary local model.
export const cloudTag = (name = "") => /:([^/:]+-)?cloud$/i.test(name.trim());

// :local constrains a request, but isn't part of the installed name.
export const catalogName = (name = "") => name.replace(/:local$/i, "");

export const isCloud = (name = "") =>
  cloudTag(name) || !!kept.models?.models.find((m) => m.name === name)?.cloud;

// A typed command has no menu row to show which source would be used.
// Match the source it requested even if the registry returns only one.
async function namedModel(text: string) {
  const cloud = cloudTag(text);
  const found = await lookUp(text);
  const choice = found.find((m) =>
    cloud ? m.cloud : !m.cloud && !isCloud(m.name),
  );
  if (choice) return choice;
  if (!cloud && found.length)
    throw new Error(
      "No local model found. Choose a cloud model explicitly to use it.",
    );
  throw new Error(`No model called ${text}`);
}

// pickModel uses a model picked in the model menu. One that isn't here
// downloads once there's a message for it. One found on ollama.com is listed
// from then on, which for one in the cloud takes a download now, of next to
// nothing.
export function pickModel(model: Model | string) {
  // /model can name a model we still have to look up. Count that time
  // as part of the pick, before the person can send another message.
  return savePrefs(async () => {
    const m = typeof model === "string" ? await namedModel(model) : model;
    const list = kept.models;
    const name = catalogName(m.name);
    const known = list?.models.find((k) => k.name === name);
    if (list && !known)
      keep("models", { ...list, models: [...list.models, { ...m, name }] });
    if (!known && m.cloud) pull(m.name);
    return { model: m.name, effort: "" };
  }, state.open?.chat.id);
}

export function pickEffort(effort: string) {
  const id = state.open?.chat.id;
  if (!id) return;
  const choice = forMessage(id);
  return savePrefs(async () => ({ model: (await choice)?.model, effort }), id);
}

// lookUp finds a model on ollama.com by its whole name: to download, and in
// Ollama Cloud.
export const lookUp = (text: string) => call<Model[]>("model.find", { text });

// useDownload is how big a model's download is, in GB, if it isn't here, once
// ollama.com says. Its size in the list is the memory it needs.
const downloads = new Map<string, number>();
export function useDownload(m?: Model): string {
  const name = m && missing(m) && !m.download ? m.name : "";
  const [, found] = useState(0);
  useEffect(() => {
    if (!name || downloads.has(name)) return;
    lookUp(name)
      .then((all) => {
        const size = all.find((f) => f.name === name)?.size;
        if (size) found(downloads.set(name, size).size);
      })
      .catch(() => {});
  }, [name]);
  return gigabytes(m?.download ?? downloads.get(name));
}

// gigabytes is a size as people say it: "523 MB", "6.6 GB" or "18 GB".
export const gigabytes = (n = 0) => {
  if (n < 1e9) return n ? `${Math.max(1, Math.round(n / 1e6))} MB` : "";
  return `${(n / 1e9).toFixed(n < 1e10 ? 1 : 0)} GB`;
};

// show shows a page: the chat, one chat, a new one, an incognito one, Settings,
// Models or Apps.
export function show(page: Page) {
  if (page === "settings" || page === "models" || page === "apps")
    return set({ page });
  set({ page: "chat" });
  if (page.startsWith("chat/")) return void openChat(page.slice(5));
  if (page === "incognito") newIncognito();
  else if (page === "new" || !state.open) newChat();
}

// blank says the chat open has nothing said in it yet.
export function blank({ open, updates }: State = state): boolean {
  const id = open?.chat.id;
  return !!id && !open!.blocks.length && !updates[id];
}

export function toggleSidebar() {
  if (!squeezed)
    localStorage.setItem(sidebarKey, state.sidebar ? "closed" : "open");
  set({ sidebar: !state.sidebar, search: null });
}

// squeeze puts the sidebar away once there's no room for it beside the chat,
// and has it back as it was once there is.
let squeezed = false;
export function squeeze(small: boolean) {
  if (small === squeezed) return;
  squeezed = small;
  const sidebar = !small && localStorage.getItem(sidebarKey) !== "closed";
  if (sidebar !== state.sidebar) set({ sidebar, search: null });
}

export function toggleEnvironment() {
  localStorage.setItem(environmentKey, state.environment ? "no" : "yes");
  set({ environment: !state.environment });
}

// sizeSidebar makes the sidebar as wide as the person drags it.
export function sizeSidebar(to: number) {
  const { min, max } = sidebarSize;
  const sidebarWidth = Math.round(Math.min(max, Math.max(min, to)));
  localStorage.setItem(sidebarWidthKey, String(sidebarWidth));
  set({ sidebarWidth });
}

// togglePanel shows or hides what changed, once the chat's begun.
export function togglePanel() {
  if (!state.open?.blocks.length) return;
  showPanel(state.panel ? null : "changes");
}

// showKeys shows or hides the list of hotkeys.
export function showKeys(keys: boolean) {
  set({ keys });
}

// waiting is the first call in the chat open that waits for the person.
export function waiting(s: State = state): Block | undefined {
  return s.open?.blocks.find((b) => b.kind === "tool" && b.state === "waiting");
}

// answer answers that call, by its keys. It has to be on screen to be allowed,
// with nothing over it: if it isn't, the chat goes to it.
export function answer(allow: boolean, always = false) {
  const b = waiting();
  if (!b) return;
  const card = document.querySelector(`[data-approval="${CSS.escape(b.id)}"]`);
  const seen = [card?.firstElementChild, card?.querySelector("button")].every(
    (e) => {
      const { left, top, height } = e?.getBoundingClientRect() ?? new DOMRect();
      const on = document.elementFromPoint(left + 8, top + height / 2);
      return !!e && !!on && e.contains(on);
    },
  );
  if (allow && !seen) {
    return card?.scrollIntoView({ block: "center", behavior: "smooth" });
  }
  approve(state.open!.chat.id, b.id, allow, always && !!b.always);
}

export const autoRequirements = "20B+ parameters and 128K+ context";

// autoWorks says whether Auto can use a cloud reviewer or the local model.
export const autoWorks = (s: State) => {
  const model = selectedModel(s);
  return isCloud(model) || (!!model && s.autoHere === model);
};

// foundAuto notes whether Auto works with a model on this computer.
export function foundAuto(model: string, works: boolean) {
  if (model !== selectedModel(state)) return;
  const autoHere = works ? model : "";
  if (state.autoHere !== autoHere) set({ autoHere });
}

// Keep changes in order within a chat. The chat.changed event carries
// the mode the agent is using, including for a turn already in progress.
const changingMode = new Map<
  string,
  { chat: Summary; mode: Summary["mode"]; saved: Promise<void> }
>();

export async function setMode(mode: Summary["mode"]) {
  const chat = state.open?.chat;
  if (!chat || !agentMode(state) || state.page !== "chat") return;
  const { id } = chat;
  if (mode === "auto" && !autoWorks(state))
    return toast(`Auto needs ${autoRequirements} for local models`);
  const previous = changingMode.get(id);
  const save = () => call<void>("chat.mode", { id, mode });
  const saved = previous ? previous.saved.then(save, save) : save();
  changingMode.set(id, { chat, mode, saved });
  try {
    await saved;
  } catch (err) {
    toast(err);
  } finally {
    if (changingMode.get(id)?.saved === saved) changingMode.delete(id);
  }
}

export function switchMode() {
  const chat = state.open?.chat;
  if (!chat) return;
  const mode = changingMode.get(chat.id)?.mode ?? chat.mode;
  return setMode(mode === "auto" ? "ask" : "auto");
}

// changeLast takes back the last message the model hasn't got to, or else
// opens the last one sent, to change it.
export function changeLast() {
  const open = state.open;
  const next = open?.queued?.at(-1);
  if (next) return void unqueue(open!.chat.id, next.id);
  const last = open?.blocks.findLast((b) => b.kind === "user");
  if (last) startEditing(last.id);
}

// search searches the sidebar's list, opening it, or with null, stops. Chats
// are found by name at once, and by what was said in them a moment later.
let searching: Promise<void> | undefined;
export function search(query: string | null) {
  if (query !== null && !state.sidebar) toggleSidebar();
  const text = query?.trim() ?? "";
  if (text.length < 2) {
    searching = undefined;
    set({ search: query, said: {} });
    return;
  }
  const current = () => searching === pending && state.search === query;
  const pending = new Promise<void>((resolve) => setTimeout(resolve, 120)).then(
    async () => {
      if (!current()) return;
      const found = await call<Found[]>("chat.search", { text }).catch(
        () => [],
      );
      if (current())
        set({ said: Object.fromEntries(found.map((f) => [f.id, f.text])) });
    },
  );
  searching = pending;
  set({ search: query, said: null });
}

// Return belongs to the query on screen when it was pressed. Typing more,
// closing search or opening another chat cancels it.
export async function firstMatch() {
  const pending = searching;
  const n = opens;
  await pending;
  if (pending === searching && n === opens && state.search !== null)
    return listed()[0];
}

const named = (c: Summary, q: string) => c.title.toLowerCase().includes(q);

// saidIn is the line that has what's searched for, in a chat whose name
// doesn't.
export function saidIn(c: Summary, s: State = state): string {
  const q = s.search?.trim().toLowerCase();
  return q && !named(c, q) ? (s.said?.[c.id] ?? "") : "";
}

// listed are the chats in the list's order: the pinned ones, then the rest,
// the latest first. While it's searched they're those found by name, then by
// what was said, with the archived ones after. ⌘1 to ⌘9 open them.
export function listed({
  chats,
  search,
  said,
}: Pick<State, "chats" | "search" | "said"> = state): Summary[] {
  const q = search?.trim().toLowerCase();
  const place = (c: Summary) =>
    (c.archived ? 4 : 0) +
    (q && !named(c, q) ? 2 : 0) +
    (c.pinned && !q ? 0 : 1);
  return chats
    .filter((c) => (q ? named(c, q) || (said && c.id in said) : !c.archived))
    .sort((a, b) => place(a) - place(b));
}
