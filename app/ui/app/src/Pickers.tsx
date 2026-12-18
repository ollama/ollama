import {
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { call, windows } from "./bridge";
import { Label, Layer, Panel, Row, Rule, panel } from "./Menu";
import {
  blank,
  pickFolder,
  pickModel,
  refresh,
  setFolder,
  setPrefs,
  setWorktree,
  useKept,
  useStore,
} from "./store";
import type { Efforts, Model, Summary, Usage } from "./types";
import {
  Icon,
  base,
  byPower,
  effortName,
  isCloud,
  modelName,
  tilde,
  tokens,
  usePlace,
} from "./ui";

// Pickers are the buttons under the message box, and their menus: the folder
// the chat works in, the model and how hard it thinks, how Ollama runs
// commands and changes, and how full the model's window is.

// look is a picker's button.
const look = (open: boolean) =>
  `inline-flex h-7 items-center gap-1.5 rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`;

// useEfforts is how hard the model in use can think.
export function useEfforts(): { levels: string[]; level: string } {
  const prefs = useStore((s) => s.app?.prefs);
  const [efforts, setEfforts] = useState<Efforts>({ levels: [] });
  useEffect(() => {
    if (!prefs?.model) return;
    call<Efforts>("model.efforts", { model: prefs.model })
      .then(setEfforts)
      .catch(() => setEfforts({ levels: [] }));
  }, [prefs?.model]);
  return {
    levels: efforts.levels,
    level: prefs?.effort || efforts.default || "",
  };
}

// featured are the models the model menu offers first, in this order.
const featured = [
  "glm-5.4:cloud",
  "kimi-k3.1-pro:cloud",
  "qwen4",
  "gemma4:12b",
];

// ModelMenu is the model button and its menu, after Claude's: the
// featured models with the number that picks them, the one in use
// checked; then Effort and More models, which open beside their row as the
// pointer comes to it. A model to download has a download mark. The
// models are kept from the last look, so the menu opens whole, and it
// looks again each time it opens.
export function ModelMenu() {
  const prefs = useStore((s) => s.app?.prefs);
  const pulls = useStore((s) => s.pulls);
  const [o] = useKept("ollama");
  const [list] = useKept("models");
  const [open, setOpen] = useState(false);
  const [sub, setSub] = useState<"" | "effort" | "more">("");
  const { levels, level } = useEfforts();
  const button = useRef<HTMLButtonElement>(null);
  const menuBox = useRef<HTMLDivElement>(null);
  const subBox = useRef<HTMLDivElement>(null);
  usePlace(menuBox, () => button.current, "above end", open);
  usePlace(
    subBox,
    () => menuBox.current?.querySelector("[data-open]"),
    "beside",
    sub,
  );

  useEffect(() => {
    if (open) refresh("models").catch(() => {});
  }, [open]);

  const close = () => {
    setOpen(false);
    setSub("");
  };
  const choose = (m: Model) => {
    close();
    pickModel(m);
  };

  // The lists keep their order as models are picked: the picks are the
  // featured models, then the one in use if it's another; More models has
  // them all, the most capable first. A featured model this computer
  // doesn't list yet is offered all the same, to download or to run in the
  // cloud. Cloud models go while cloud is off in Settings.
  const cloudOn = o?.cloud !== false;
  const all = byPower((list?.models ?? []).filter((m) => cloudOn || !m.cloud));
  const picks = featured
    .map(
      (name): Model =>
        all.find((m) => m.name === name) ?? {
          name,
          label: name.replace(/:cloud$/, ""),
          cloud: name.endsWith(":cloud"),
          installed: false,
        },
    )
    .filter((m) => cloudOn || !m.cloud);
  const used = all.find((m) => m.name === prefs?.model);
  if (used && !picks.some((m) => m.name === used.name)) picks.push(used);

  // While the menu's open, a pick's number picks it, rather than typing in
  // the message box.
  useEffect(() => {
    if (!open) return;
    const keys = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const n = Number(e.key);
      if (!(n >= 1 && n <= picks.length)) return;
      e.preventDefault();
      choose(picks[n - 1]);
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  if (!prefs) return null;
  const thinks = levels.some((e) => e !== "off");
  // mark is a model's download or cloud mark, or how far it's downloaded.
  const progress = (m: Model) => {
    const p = pulls[m.name];
    if (!p || p.done) return undefined;
    return `${p.total ? Math.round((100 * (p.completed ?? 0)) / p.total) : 0}%`;
  };
  const mark = (m: Model) =>
    !m.cloud &&
    !m.installed &&
    !progress(m) && (
      <span className="text-subtle" title="Downloads when picked">
        <Icon name="arrow.down.circle" size={12.5} />
      </span>
    );

  return (
    <>
      <button
        ref={button}
        type="button"
        title="Pick the model and effort"
        aria-label="Model"
        aria-expanded={open}
        onClick={() => (open ? close() : setOpen(true))}
        className={`inline-flex h-7 max-w-[280px] items-center gap-1.5 rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`}
      >
        <span className="truncate">{modelName(prefs.model)}</span>
        {thinks && level && level !== "off" && (
          <span className="truncate text-muted">{effortName(level)}</span>
        )}
      </button>
      {open && (
        <Layer onClose={close}>
          <Panel ref={menuBox} className="min-w-[240px]">
            {!list && <Row label="Finding models…" />}
            {picks.map((m, i) => (
              <Row
                key={m.name}
                label={modelName(m.name)}
                tag={mark(m)}
                value={progress(m)}
                checked={m.name === prefs.model}
                hotkey={String(i + 1)}
                onHover={() => setSub("")}
                onClick={() => choose(m)}
              />
            ))}
            <Rule />
            <Row
              label="Effort"
              value={effortName(level || "off")}
              more
              open={sub === "effort"}
              onHover={() => setSub("effort")}
              onClick={() => setSub("effort")}
            />
            <Rule />
            <Row
              label="More models"
              more
              open={sub === "more"}
              onHover={() => setSub("more")}
              onClick={() => setSub("more")}
            />
          </Panel>
          {sub && (
            <Panel ref={subBox} className="max-w-[320px] min-w-[200px]">
              {sub === "effort" &&
                (levels.length ? levels : ["off"]).map((e) => (
                  <Row
                    key={e}
                    label={effortName(e)}
                    checked={(level || "off") === e}
                    onClick={() => {
                      setPrefs({ effort: e });
                      close();
                    }}
                  />
                ))}
              {sub === "more" &&
                all.map((m) => (
                  <Row
                    key={m.name}
                    label={m.label || m.name}
                    tag={mark(m)}
                    value={progress(m)}
                    checked={m.name === prefs.model}
                    onClick={() => choose(m)}
                  />
                ))}
            </Panel>
          )}
        </Layer>
      )}
    </>
  );
}

// modes are how Ollama runs commands and file changes.
const modes = [
  { id: "auto", label: "Auto", note: "A cloud reviewer okays safe actions" },
  { id: "ask", label: "Ask", note: "Asks before each action" },
] as const;

// useMode is the mode Ollama runs in, by name.
export function useMode(): string {
  const auto = useStore((s) => s.app?.prefs.mode === "auto");
  const cloud = useStore((s) => isCloud(s.app?.prefs.model));
  return auto && cloud ? "Auto" : "Ask";
}

// ModeMenu is the mode button beside the model's, and its menu, after
// Claude's. Auto runs only with a cloud model: its reviewer is in Ollama
// Cloud, and what a model on this computer does stays on it. With one, the
// button says Ask, as Go runs it (Prefs.policy), and Auto waits for a
// cloud model. While the menu's open, a mode's number picks it.
export function ModeMenu() {
  const mode = useStore((s) => s.app?.prefs.mode);
  const model = useStore((s) => s.app?.prefs.model ?? "");
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menuBox = useRef<HTMLDivElement>(null);
  usePlace(menuBox, () => button.current, "above end", open);
  const cloud = isCloud(model);

  const choose = (id: (typeof modes)[number]["id"]) => {
    if (id === "auto" && !cloud) return;
    setOpen(false);
    setPrefs({ mode: id });
  };

  useEffect(() => {
    if (!open) return;
    const keys = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const n = Number(e.key);
      if (!(n >= 1 && n <= modes.length)) return;
      e.preventDefault();
      choose(modes[n - 1].id);
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  if (!mode) return null;
  const runs = mode === "auto" && cloud ? "auto" : "ask";
  return (
    <>
      <button
        ref={button}
        type="button"
        title="Pick how Ollama runs commands and changes"
        aria-label="Mode"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={`inline-flex h-7 items-center rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`}
      >
        {runs === "auto" ? "Auto" : "Ask"}
      </button>
      {open && (
        <Layer onClose={() => setOpen(false)}>
          <Panel ref={menuBox} className="w-[300px]">
            <Label>Mode</Label>
            {modes.map((m, i) => {
              const off = m.id === "auto" && !cloud;
              return (
                <Row
                  key={m.id}
                  label={
                    off ? (
                      <span className="text-muted">{m.label}</span>
                    ) : (
                      m.label
                    )
                  }
                  note={off ? "Only with cloud models" : m.note}
                  checked={runs === m.id}
                  hotkey={off ? undefined : String(i + 1)}
                  onClick={off ? undefined : () => choose(m.id)}
                />
              );
            })}
          </Panel>
        </Layer>
      )}
    </>
  );
}

// folderName is a folder by its last part, or the home folder's own name.
export function folderName(path: string, home = ""): string {
  return path === home ? "Home folder" : base(path) || path;
}

// FolderButton is the folder a new chat will work in, under the message
// box. Once the chat begins, it works there: the folder shows in the
// environment card instead, unless it's gone and there's another to choose.
export function FolderButton() {
  const chat = useStore((s) =>
    blank(s) || s.open?.chat.gone ? s.open?.chat : undefined,
  );
  const home = useStore((s) => s.app?.user.home);
  const usual = useStore((s) => s.app?.folder);
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  if (!chat) return null;
  const { folder } = chat;
  const chosen = folder && folder !== usual && !chat.gone;
  return (
    <>
      <button
        ref={button}
        type="button"
        title={chosen ? `Works in ${tilde(folder, home)}` : undefined}
        aria-label="Folder"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={`${look(open)} max-w-[320px]`}
      >
        <Icon name="folder" size={13} />
        <span className={`truncate ${chosen ? "" : "text-muted"}`}>
          {chosen ? folderName(folder, home) : "Choose folder"}
        </span>
        {chat.worktree && (
          <>
            <span className="ml-1.5">
              <Icon name="branch" size={12} />
            </span>
            Worktree
          </>
        )}
      </button>
      {open && (
        <FolderMenu
          chat={chat}
          button={button}
          onClose={() => setOpen(false)}
        />
      )}
    </>
  );
}

// recents is how many of the folders other chats work in the menu has.
const recents = 5;

// FolderMenu is where a new chat can work: no folder in particular, which is
// Ollama's own, the ones other chats do, or another to choose. In a Git
// repository it can be a worktree of its own.
function FolderMenu({
  chat,
  button,
  onClose,
}: {
  chat: Summary;
  button: RefObject<HTMLElement | null>;
  onClose(): void;
}) {
  const chats = useStore((s) => s.chats);
  const home = useStore((s) => s.app?.user.home);
  const usual = useStore((s) => s.app?.folder ?? "");
  const pick = useStore((s) => s.app?.host.folders);
  const box = useRef<HTMLDivElement>(null);
  usePlace(box, () => button.current, "above start", chat.branch);
  const folder = chat.folder || usual;
  const others = new Set(chats.map((c) => c.from || c.folder || usual));
  others.delete(usual);
  const list = [...others].slice(0, recents);
  if (folder !== usual && !chat.gone && !list.includes(folder))
    list.unshift(folder);
  const choose = (f: string) => () => {
    onClose();
    if (f !== folder) setFolder(chat.id, f);
  };
  return (
    <Layer onClose={onClose}>
      <Panel ref={box} className="w-[300px]">
        <Row
          label="No folder"
          note={`New files go in ${tilde(usual, home)}`}
          checked={folder === usual}
          onClick={choose(usual)}
        />
        {list.map((f) => (
          <Row
            key={f}
            label={tilde(f, home)}
            checked={f === folder}
            onClick={choose(f)}
          />
        ))}
        {pick && (
          <Row
            label="Choose another…"
            hotkey={windows ? "Ctrl+O" : "⌘O"}
            onClick={() => {
              onClose();
              pickFolder(chat.id);
            }}
          />
        )}
        {chat.branch && !chat.gone && (
          <>
            <Rule />
            <Row
              label="Work in a new worktree"
              note="The last commit, on a branch of its own"
              checked={chat.worktree}
              onClick={() => setWorktree(chat.id, !chat.worktree)}
            />
          </>
        )}
      </Panel>
    </Layer>
  );
}

// useUsage is how a chat and the model in use get on: how full its window is,
// and what it takes of this computer. It's asked for as a reply begins and
// ends, and every other second while it's on show; as a reply goes, the chat
// itself says how full it gets.
function useUsage(chat: Summary | undefined, shown: boolean) {
  const model = useStore((s) => s.app?.prefs.model);
  const [last, setLast] = useState<Usage & { of: string }>();
  const id = chat?.id;
  const working = chat?.status === "working";
  const of = `${id} ${model}`;
  useEffect(() => {
    if (!id || !model) return;
    let gone = false;
    const ask = () =>
      call<Usage>("chat.usage", { id, model })
        .then((u) => !gone && setLast({ ...u, of }))
        .catch(() => {});
    ask();
    const again = shown ? setInterval(ask, 2000) : 0;
    return () => {
      gone = true;
      clearInterval(again);
    };
  }, [of, working, shown]);
  if (last?.of !== of) return undefined;
  return model === chat?.model ? { ...last, ...chat?.context } : last;
}

// ContextMenu is how full the model's window is, once a chat has begun, as a
// ring that fills, and darkens as it nears full. It opens to what fills it,
// and how the model runs.
export function ContextMenu() {
  const chat = useStore((s) => (blank(s) ? undefined : s.open?.chat));
  const model = useStore((s) => s.app?.prefs.model);
  const [open, setOpen] = useState(false);
  const usage = useUsage(chat, open);
  const button = useRef<HTMLButtonElement>(null);
  const box = useRef<HTMLDivElement>(null);
  usePlace(box, () => button.current, "above end", open && !!usage);
  if (!chat || !model) return null;
  const full = usage?.window ? Math.min(1, usage.used / usage.window) : 0;
  return (
    <>
      <button
        ref={button}
        type="button"
        title={`${Math.round(full * 100)}% of context used`}
        aria-label="Context"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={`${look(open)} shrink-0 !px-1.5`}
      >
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden>
          <circle
            cx="7"
            cy="7"
            r="5.5"
            fill="none"
            strokeWidth="2.5"
            className="stroke-line2"
          />
          <circle
            cx="7"
            cy="7"
            r="5.5"
            fill="none"
            strokeWidth="2.5"
            pathLength="1"
            strokeDasharray={`${full} 1`}
            transform="rotate(-90 7 7)"
            className={`transition-[stroke-dasharray,stroke] duration-300 ${full >= 0.85 ? "stroke-ink" : "stroke-text2"}`}
          />
        </svg>
      </button>
      {open && usage && (
        <Layer onClose={() => setOpen(false)}>
          <div
            ref={box}
            className={`${panel} w-[300px] animate-menu !p-4 text-[13px] leading-5 tabular-nums`}
          >
            <Fill usage={usage} />
            <div className="my-3.5 h-px bg-line" />
            <Running model={model} usage={usage} />
          </div>
        </Layer>
      )}
    </>
  );
}

// Fill is what's in the model's window.
function Fill({ usage: u }: { usage: Usage }) {
  const { used, window, limit, system = 0, tools = 0 } = u;
  // A window of 262144 is 256K, as in Settings, and one of 200000 is 200K.
  const k = window % 1024 ? 1000 : 1024;
  const before = Math.min(system + tools, used);
  const parts = [
    ["Messages", used - before, "bg-ink"],
    ["Tools", Math.min(tools, before), "bg-ink/45"],
    ["Instructions", before - Math.min(tools, before), "bg-ink/20"],
  ] as const;
  return (
    <>
      <Fact label={<b className="font-semibold text-ink">Context</b>}>
        {window ? `${tokens(used, k)} of ${tokens(window, k)}` : tokens(used)}
      </Fact>
      {!!window && (
        <div className="mt-2 mb-2.5 flex h-2 overflow-hidden rounded-full bg-active">
          {parts.map(([label, n, color]) => (
            <div
              key={label}
              className={`transition-[width] duration-300 ${color}`}
              style={{ width: `${(n / window) * 100}%` }}
            />
          ))}
        </div>
      )}
      {before > 0 &&
        parts.map(([label, n, color]) => (
          <Fact
            key={label}
            label={
              <span className="flex items-center gap-2">
                <span className={`size-2 rounded-[2.5px] ${color}`} />
                {label}
              </span>
            }
          >
            {tokens(n, k)}
          </Fact>
        ))}
      <p className="m-0 mt-2 text-[12px] leading-4 text-muted">
        {window
          ? `Earlier messages are summarized at ${tokens(limit, k)}.`
          : "How much fits shows once the model loads."}
      </p>
    </>
  );
}

// Running is how the model runs: where, how fast, and in how much of this
// computer's memory.
function Running({ model, usage: u }: { model: string; usage: Usage }) {
  const { size = 0, gpu = 0, memory } = u;
  const gb = (n: number) =>
    (n / 2 ** 30).toFixed(n < 10 * 2 ** 30 ? 1 : 0).replace(/\.0$/, "");
  const share = size && Math.round((gpu / size) * 100);
  const on =
    share >= 100 ? "GPU" : share ? `${share}% GPU, ${100 - share}% CPU` : "CPU";
  return (
    <>
      <Fact
        label={<b className="font-semibold text-ink">{modelName(model)}</b>}
      >
        {u.quantization}
      </Fact>
      {u.cloud && <Fact label="Runs on">Ollama Cloud</Fact>}
      {!u.cloud && (
        <>
          <Fact label="Runs on">{size ? on : "Not loaded"}</Fact>
          {!!size && (
            <Fact label="Memory">
              {memory ? `${gb(size)} of ${gb(memory)} GB` : `${gb(size)} GB`}
            </Fact>
          )}
        </>
      )}
      {!!u.speed && <Fact label="Speed">{Math.round(u.speed)} tokens/s</Fact>}
      {u.machine && <Fact label="Computer">{u.machine}</Fact>}
    </>
  );
}

// Fact is a line of either: what it is, and how much.
function Fact({ label, children }: { label: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex justify-between gap-4 py-0.5 text-muted">
      <span className="shrink-0">{label}</span>
      <span className="truncate text-ink">{children}</span>
    </div>
  );
}
