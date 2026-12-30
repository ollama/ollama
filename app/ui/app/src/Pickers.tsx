import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { call, windows } from "./bridge";
import { flushSync } from "react-dom";
import { Drawn } from "./icons";
import { Layer, Panel, Row, Rule, keepInView, panel } from "./Menu";
import { Letters, matched, plain } from "./match";
import { useGlide } from "./motion";
import {
  blank,
  catalogName,
  cloudTag,
  lookUp,
  menuModels,
  pickEffort,
  pickFolder,
  pickModel,
  refresh,
  selectedModel,
  selection,
  setFolder,
  setMode,
  setWorktree,
  signedOut,
  useKept,
  useStore,
  autoWorks,
  foundAuto,
  gigabytes,
} from "./store";
import type { Efforts, Model, Pull, Summary, Usage } from "./types";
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
  `inline-flex h-7 items-center rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`;

// efforts are what each model said last, so what shows them opens whole.
const efforts = new Map<string, Efforts>();

// useEfforts is how hard the model in use can think.
export function useEfforts(): { levels: string[]; level: string } {
  const model = useStore(selectedModel);
  const chosen = useStore((s) => selection(s)?.effort ?? "");
  const status = useStore((s) => s.open?.chat.status);
  const [, setSaid] = useState<Efforts>();
  useEffect(() => {
    if (!model) return;
    call<Efforts>("model.efforts", { model })
      .then((e) => {
        efforts.set(model, e);
        setSaid(e);
        foundAuto(model, !!e.auto);
      })
      .catch(() => {});
    // How much context a model here has is known once it's loaded, as a
    // reply begins.
  }, [model, status]);
  const now = efforts.get(model);
  const levels = now?.levels ?? [];
  return {
    levels,
    // The one saved may be for another model.
    level: !now || levels.includes(chosen) ? chosen : (now.default ?? ""),
  };
}

// useModels are the models there are, biggest first. Cloud models go while cloud
// is off in Settings. One that's also here goes by its whole name.
export function useModels(): Model[] {
  const [o] = useKept("ollama");
  const [list] = useKept("models");
  const gone = useStore((s) => s.removing);
  const all = list?.models ?? [];
  return byPower(
    all
      .filter((m) => (o?.cloud !== false || !m.cloud) && !gone.includes(m.name))
      .map((m) =>
        m.cloud && all.some((o) => o.name === m.label)
          ? { ...m, label: m.name }
          : m,
      ),
  );
}

// shortlist is how many models the model menu offers first.
const shortlist = 4;

// percent is how far a model's downloaded.
const percent = (p: Pull) =>
  `${p.total ? Math.floor((100 * (p.completed ?? 0)) / p.total) : 0}%`;

// ModelMenu is the model button and its menu: the models last used, with
// the number that picks them and the one in use checked; then Effort, and
// More models. Effort and More models open beside their row as the pointer
// comes to it, and typing searches More models. A model to download has a
// download mark. The models are kept from the last look, so the menu opens
// whole, and it looks again each time it opens.
export function ModelMenu() {
  const model = catalogName(useStore(selectedModel));
  const pulls = useStore((s) => s.pulls);
  const recommendations = useStore((s) => s.recommendations);
  const [list] = useKept("models");
  const chats = useStore((s) => s.chats);
  const [open, setOpen] = useState(false);
  const [sub, setSub] = useState<"" | "effort" | "more">("");
  const [query, setQuery] = useState("");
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
    setQuery("");
  };
  // Once they've typed, More models stays, wherever the pointer goes.
  const show = (what: typeof sub) => () => query || setSub(what);
  const choose = (m: Model) => {
    close();
    pickModel(m);
  };

  // The picks are the models used last: the one in use, then those of the
  // latest chats, and until there are enough, those recommended for this
  // computer. They show biggest first, as More models does, so a pick keeps
  // its number as others are picked. Signed out, cloud ones are only in More
  // models, but for the one in use.
  const all = useModels();
  const out = useStore(signedOut);
  const shown = menuModels(all, { recommendations, pulls, selected: model });
  const offered = shown.filter((m) => !out || !m.cloud || m.name === model);
  const last: string[] = [];
  const use = (name = "") => {
    name = catalogName(name).replace(/:latest$/, "");
    if (!last.includes(name) && offered.some((m) => m.name === name)) {
      last.push(name);
    }
  };
  use(model);
  chats.forEach((c) => use(c.model));
  all.filter((m) => m.recommended).forEach((m) => use(m.name));
  const picks = all.filter((m) => last.slice(0, shortlist).includes(m.name));

  // While the menu's open, a pick's number picks it, rather than typing in
  // the message box, and anything else typed goes to the search.
  useEffect(() => {
    if (!open) return;
    const keys = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || sub === "more") return;
      const n = Number(e.key);
      if (n >= 1 && n <= picks.length) {
        e.preventDefault();
        choose(picks[n - 1]);
      } else if (/^[a-z\d]$/i.test(e.key)) {
        // The search has the cursor by the time the letter's typed.
        flushSync(() => setSub("more"));
      }
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  const thinks = levels.some((e) => e !== "off");
  // Some only think or don't, which has no name to show by the model's.
  const switches = levels.includes("on");
  // mark is a model's download or cloud mark, or how far it's downloaded.
  const progress = (m: Model) => {
    const p = pulls[m.name];
    if (!p || p.done) return undefined;
    return percent(p);
  };
  const mark = (m: Model) => {
    const downloads = !m.cloud && !m.installed && !progress(m);
    if (!m.cloud && !downloads) return null;
    return (
      <span
        className="flex shrink-0 text-subtle"
        title={m.cloud ? "Cloud" : "Downloads when you send a message"}
      >
        <Icon name={m.cloud ? "cloud" : "arrow.down.circle"} size={12.5} />
      </span>
    );
  };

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
        <span className="truncate">{modelName(model) || "Choose model"}</span>
        {isCloud(model) && <span className="shrink-0 text-muted">Cloud</span>}
        {thinks && !switches && level && level !== "off" && (
          <span className="shrink-0 text-muted @max-[420px]/row:in-[:has(>[aria-label=Folder])]:hidden">
            {effortName(level)}
          </span>
        )}
      </button>
      {open && (
        <Layer onClose={close}>
          <Panel ref={menuBox} className="max-w-[320px] min-w-[240px]">
            {!list && <Row label="Finding models…" />}
            {picks.map((m, i) => (
              <Row
                key={m.name}
                label={m.label || m.name}
                tag={mark(m)}
                value={progress(m) ?? gigabytes(m.download)}
                checked={m.name === model}
                hotkey={String(i + 1)}
                onHover={show("")}
                onClick={() => choose(m)}
              />
            ))}
            <Rule />
            {thinks && levels.length > 1 && (
              <>
                <Row
                  label={switches ? "Thinking" : "Effort"}
                  value={effortName(level || "off")}
                  more
                  open={sub === "effort"}
                  onHover={show("effort")}
                  onClick={show("effort")}
                />
                <Rule />
              </>
            )}
            <Row
              label="More models"
              more
              open={sub === "more"}
              onHover={show("more")}
              onClick={show("more")}
            />
          </Panel>
          {sub && (
            <Panel
              ref={subBox}
              className="flex max-w-[320px] min-w-[200px] flex-col"
            >
              {sub === "effort" &&
                levels.map((e) => (
                  <Row
                    key={e}
                    label={effortName(e)}
                    checked={(level || "off") === e}
                    onClick={() => {
                      pickEffort(e);
                      close();
                    }}
                  />
                ))}
              {sub === "more" && (
                <MoreModels
                  models={menuModels(all, {
                    recommendations,
                    pulls,
                    selected: model,
                    query,
                  })}
                  query={query}
                  onQuery={setQuery}
                  onPick={choose}
                  row={(m) => ({
                    tag: mark(m),
                    value: progress(m),
                    checked: m.name === model,
                  })}
                />
              )}
            </Panel>
          )}
        </Layer>
      )}
    </>
  );
}

// useLookUp asks ollama.com for a model by its whole name as it's typed, and is
// whether there's enough to ask, and what it said.
export function useLookUp(query: string) {
  const [asked, setAsked] = useState<{
    q: string;
    models: Model[];
    failed?: string;
  }>();
  const q = query.trim();
  const asks = plain(q).length > 1;
  useEffect(() => {
    if (!asks) return;
    let live = true;
    // It's asked once they stop typing.
    const t = setTimeout(
      () =>
        lookUp(q)
          .then((models) => live && setAsked({ q, models }))
          .catch(
            (err: Error) =>
              live && setAsked({ q, models: [], failed: err.message }),
          ),
      200,
    );
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q, asks]);
  return { asks, answer: asks && asked?.q === q ? asked : undefined };
}

// MoreModels is every model, under a search that has the cursor. The letters
// that match stay dark as the rest go gray. One that isn't listed is found by
// its whole name on ollama.com, to download or use in the cloud. Return picks
// the row that's selected: the one that's just what was typed, or starts with
// it, or else the first, until the arrows or the pointer select another. The
// menu stays the size it opened.
function MoreModels({
  models,
  query,
  onQuery,
  onPick,
  row,
}: {
  models: Model[];
  query: string;
  onQuery(q: string): void;
  onPick(m: Model): void;
  row(m: Model): Partial<Parameters<typeof Row>[0]>;
}) {
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const pointer = useRef("");
  const [highlighted, setHighlighted] = useState<string>();
  const find = (q: string) =>
    models.flatMap((m) => {
      if (m.cloud && /:local$/i.test(q.trim())) return [];
      // By its whole name too, which says it's in the cloud.
      for (const name of [m.label || m.name, m.name]) {
        const letters = matched(name, q);
        if (letters) return [{ m, name, letters }];
      }
      return [];
    });
  const { asks, answer } = useLookUp(query);
  const listed = find(query);
  const same = (a: Model) => (b: Model) =>
    a.name.toLowerCase() === b.name.toLowerCase();
  const q = query.trim();
  const others = (answer?.models ?? []).filter(
    (m) => !listed.some((f) => same(m)(f.m)),
  );
  const whole = (m: Model) => ({
    m,
    name: m.name,
    letters: matched(m.name, q) ?? new Set<number>(),
  });
  const found = [
    // One in the cloud goes by its whole name beside the same one to download.
    ...listed.map((f) => ({
      ...(others.some((m) => m.name === f.name) ? whole(f.m) : f),
      size: "",
    })),
    ...others.map((m) => ({
      ...whole(models.find(same(m)) ?? m),
      size: gigabytes(m.size),
    })),
  ];
  // Lookup can add rows after the person types. Pick a local row by
  // default, and keep a deliberate selection by name as the list changes.
  const typed = plain(q);
  const names = found.map(({ m, name }) =>
    m.cloud === cloudTag(q) ? plain(name) : "",
  );
  const exact = names.indexOf(typed);
  const starts = names.findIndex((n) => n.startsWith(typed));
  const at =
    highlighted !== undefined
      ? found.findIndex(({ m }) => m.name === highlighted)
      : !typed
        ? -1
        : exact >= 0
          ? exact
          : starts >= 0
            ? starts
            : names.findIndex(Boolean);
  useGlide(list);
  // The cursor goes back to where it was as the menu closes.
  useLayoutEffect(() => {
    const was = document.activeElement as HTMLElement | null;
    input.current!.focus({ preventScroll: true });
    return () => was?.focus({ preventScroll: true });
  }, []);
  useEffect(() => keepInView(list.current, at), [at]);

  return (
    <>
      <label className="flex shrink-0 items-center gap-2 px-2.5 py-1 text-muted">
        <Icon name="magnifyingglass" size={12.5} />
        <input
          ref={input}
          type="search"
          value={query}
          onChange={(e) => {
            const q = e.target.value;
            const box = input.current!.closest<HTMLElement>("[role=menu]")!;
            // Letters drawn apart take a little more room than together.
            box.style.width ||= box.offsetWidth + 2 + "px";
            box.style.height ||= box.offsetHeight + "px";
            onQuery(q);
            setHighlighted(undefined);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape" && query) {
              e.stopPropagation();
              onQuery("");
              setHighlighted(undefined);
            }
            if (e.key === "Enter") {
              // The message box has the cursor next, and isn't to have this.
              e.preventDefault();
              if (found[at]) onPick(found[at].m);
            }
            const by = { ArrowDown: 1, ArrowUp: -1 }[e.key];
            if (!by) return;
            e.preventDefault();
            if (!found.length) return;
            const next = Math.min(Math.max(at + by, 0), found.length - 1);
            setHighlighted(found[next].m.name);
          }}
          placeholder="Search"
          aria-label="Search models"
          autoComplete="off"
          spellCheck={false}
          className="w-0 flex-1 bg-transparent text-[14px] leading-5 text-ink outline-none placeholder:text-muted [&::-webkit-search-cancel-button]:appearance-none"
        />
      </label>
      <Rule />
      <div
        ref={list}
        className="relative -mx-1 -mb-1 min-h-0 flex-1 overflow-y-auto px-1 pb-1 [&::-webkit-scrollbar]:w-0"
        // Rows that move under a pointer that doesn't aren't selected.
        onMouseMove={(e) => {
          const spot = `${e.clientX},${e.clientY}`;
          if (spot === pointer.current) return;
          pointer.current = spot;
          const to = (e.target as Element).closest("[data-row]");
          setHighlighted(to?.getAttribute("data-row") ?? undefined);
        }}
        onMouseLeave={() => query || setHighlighted(undefined)}
      >
        {found.map(({ m, name, letters, size }, i) => (
          <div key={m.name} data-row={m.name}>
            <Row
              {...row(m)}
              value={row(m).value || size}
              label={<Letters name={name} found={letters} />}
              selected={i === at}
              onClick={() => onPick(m)}
            />
          </div>
        ))}
        {models.length > 0 && !found.length && (
          <div className="px-2.5 py-1 text-[14px] leading-5 text-muted first-letter:uppercase">
            {asks && !answer
              ? "Looking on ollama.com\u2026"
              : (answer?.failed ?? "Nothing found")}
          </div>
        )}
      </div>
    </>
  );
}

// modes are how Ollama runs commands and file changes.
const modes = [
  {
    id: "ask",
    label: "Ask",
    icon: "hand.raised",
    note: "Edits files, asks before commands",
  },
  {
    id: "auto",
    label: "Auto",
    icon: "forward",
    note: "Approves safe actions for you",
  },
] as const;

// ModeMenu is the mode button, first under the message box, and its menu. Auto's
// reviewer is in Ollama Cloud for a model there. For one here it's the model
// itself, if it has enough context (Server.auto in Go). If not, the button says
// Ask, as that's how it runs. While the menu's open, a mode's number picks it.
export function ModeMenu() {
  const mode = useStore((s) => s.open?.chat.mode);
  const works = useStore(autoWorks);
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menuBox = useRef<HTMLDivElement>(null);
  usePlace(menuBox, () => button.current, "above start", open);

  const choose = (id: (typeof modes)[number]["id"]) => {
    if (id === "auto" && !works) return;
    setOpen(false);
    setMode(id);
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
  const runs = mode === "auto" && works ? "auto" : "ask";
  const now = modes.find((m) => m.id === runs)!;
  return (
    <>
      <button
        ref={button}
        type="button"
        title="Pick how Ollama runs commands and changes"
        aria-label="Mode"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        // As wide for Ask as for Auto, so what's beside it stays.
        className={`${look(open)} min-w-[73px] shrink-0 gap-1.5 !pl-2`}
      >
        <Drawn name={now.icon} size={18} />
        {now.label}
      </button>
      {open && (
        <Layer onClose={() => setOpen(false)}>
          <Panel ref={menuBox} className="w-[300px]">
            {modes.map((m, i) => {
              const off = m.id === "auto" && !works;
              return (
                <Row
                  key={m.id}
                  icon={m.icon}
                  label={
                    off ? (
                      <span className="text-muted">{m.label}</span>
                    ) : (
                      m.label
                    )
                  }
                  note={off ? "Needs a 128k context window" : m.note}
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
        className={`${look(open)} max-w-[320px] min-w-0 gap-1.5 !pl-2`}
      >
        <Drawn name="folder" size={18} />
        <span
          className={`truncate ${chosen ? "" : "text-muted @max-[420px]/row:hidden"}`}
        >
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
              note="A separate copy on its own branch"
              checked={chat.worktree}
              onClick={() => setWorktree(chat.id, !chat.worktree)}
            />
          </>
        )}
      </Panel>
    </Layer>
  );
}

// useUsage is how full the window of the model in use is. It's asked for as a
// reply begins and ends, and every other second while it's on show; as a reply
// goes, the chat itself says how full it gets.
function useUsage(chat: Summary | undefined, shown: boolean) {
  const model = useStore(selectedModel);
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

// ContextMenu is how full the model's window is, once there's something in it, as
// a ring that fills, and darkens as it nears full. It opens to what fills it. Its
// place is kept until then, so nothing moves as it comes.
export function ContextMenu() {
  const chat = useStore((s) => (blank(s) ? undefined : s.open?.chat));
  const model = useStore(selectedModel);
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
        className={`${look(open)} shrink-0 gap-1.5 !px-1.5 ${usage?.used ? "" : "invisible"}`}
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
    ["Messages", used - before, "bg-chart-blue"],
    ["Tools", Math.min(tools, before), "bg-chart-green"],
    ["Instructions", before - Math.min(tools, before), "bg-chart-purple"],
  ] as const;
  return (
    <>
      <Fact label={<b className="font-semibold text-ink">Context</b>}>
        {window ? `${tokens(used, k)} of ${tokens(window, k)}` : tokens(used)}
      </Fact>
      {!!window && (
        <div className="mt-2 mb-2.5 flex h-1.5 gap-px overflow-hidden rounded-full bg-active">
          {parts.map(
            ([label, n, color]) =>
              n > 0 && (
                <div
                  key={label}
                  className={`min-w-1 rounded-[1.5px] transition-[width] duration-300 ${color}`}
                  style={{ width: `${(n / window) * 100}%` }}
                />
              ),
          )}
        </div>
      )}
      {before > 0 &&
        parts
          .filter(([, n]) => n > 0)
          .map(([label, n, color]) => (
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
          : "Available once the model loads."}
      </p>
    </>
  );
}

// Fact is a line of it: what it is, and how much.
function Fact({ label, children }: { label: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex justify-between gap-4 py-0.5 text-muted">
      <span className="shrink-0">{label}</span>
      <span className="truncate text-ink">{children}</span>
    </div>
  );
}
