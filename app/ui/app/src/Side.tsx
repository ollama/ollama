import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import { call, windows } from "./bridge";
import { named } from "./Keys";

import {
  agentMode,
  get,
  gigabytes,
  reveal,
  showPanel,
  toggleEnvironment,
  togglePanel,
  useStore,
  widen,
  type State,
} from "./store";
import type { Changed, Code, Summary } from "./types";
import { Highlight } from "./Highlight";
import { folderName } from "./Pickers";
import { Choice, CopyButton, Icon, drag, tilde } from "./ui";

// What's beside a chat, at the right: a short list of where
// it works, and the panel that opens in its place with what changed, each
// in a bubble.
const widthKey = "panel-width";

// begun is the chat open, once something's been said in it, in agent mode,
// which is what has things to show here.
export const begun = (s: State) =>
  agentMode(s) &&
  s.page === "chat" &&
  s.open?.blocks.length &&
  !s.open.chat.incognito
    ? s.open.chat
    : undefined;

// withPanel is the chat the panel is beside, if it's out: with what changed, or
// in developer mode, a request.
export const withPanel = (s: State) => {
  if (s.panel !== "request") return s.panel ? begun(s) : undefined;
  return s.app?.prefs.developer && s.page === "chat" && s.reply
    ? s.open?.chat
    : undefined;
};

// toggleSide closes what's at the right, or opens it: the card, or with no
// room for it beside the chat, or nothing to say in it, the panel.
export function toggleSide() {
  if (!agentMode(get())) return;
  if (get().panel) return showPanel(null);
  const chat = begun(get());
  if (document.querySelector("[data-fits]") && chat && hasPlaces(chat))
    return toggleEnvironment();
  togglePanel();
}

// hasPlaces says there's something to say of where a chat works: a folder
// picked for it, the branch it's on, or files it changed.
export const hasPlaces = (chat: Summary) =>
  (!!chat.folder && chat.folder !== get().app?.folder) ||
  !!chat.branch ||
  !!chat.changed;

// Environment is where the chat works, in a card at the window's top right
// while the panel's away. Its corner's button closes it, and opens it again
// from the same place, beside the one for what changed.
export function Environment() {
  const chat = useStore(begun);
  const panel = useStore((s) => s.panel);
  if (!chat || panel || !hasPlaces(chat)) return null;
  const moves =
    "origin-top-right transition-[opacity,scale,visibility] duration-200 ease-out";
  return (
    <div className="relative in-[[data-roomy]]:w-[228px]">
      <div
        className={`flex justify-end pt-1 pr-2 ${moves} in-[[data-roomy]]:invisible in-[[data-roomy]]:opacity-0`}
      >
        <Corner
          icon="changes"
          label="Changes"
          hotkey="⇧⌘D"
          onClick={() => showPanel("changes")}
        >
          {!!chat.changed && (
            <span className="text-[12.5px] tabular-nums">{chat.changed}</span>
          )}
        </Corner>
        <Corner
          icon="panel"
          label="Show environment"
          hotkey="⌥⌘B"
          onClick={toggleSide}
        />
      </div>
      <div
        className={`float invisible absolute top-0 right-0 w-[228px] scale-90 rounded-[18px] p-1 text-[13px] [&>button:first-of-type]:w-[calc(100%-36px)] opacity-0 ${moves} in-[[data-roomy]]:visible in-[[data-roomy]]:scale-100 in-[[data-roomy]]:opacity-100 in-[[data-roomy]]:duration-300 in-[[data-roomy]]:ease-arrive`}
      >
        <Places chat={chat} />
      </div>
    </div>
  );
}

function Corner({
  icon,
  label,
  hotkey,
  onClick,
  children,
}: {
  icon: string;
  label: string;
  hotkey: string;
  onClick(): void;
  children?: ReactNode;
}) {
  return (
    <button
      type="button"
      title={`${label} (${named(hotkey)})`}
      aria-label={label}
      onClick={onClick}
      className="flex h-7 min-w-7 items-center justify-center gap-1.5 rounded-[8px] px-1.5 text-text2 hover:bg-glass-hover hover:text-ink"
    >
      <Icon name={icon} size={15} />
      {children}
    </button>
  );
}

function Places({ chat }: { chat: Summary }) {
  const home = useStore((s) => s.app?.user.home);
  const canReveal = useStore((s) => s.app?.host.reveal);
  const usual = useStore((s) => s.app?.folder);
  const { branch, changed = 0 } = chat;
  return (
    <>
      <span className="absolute top-1 right-2">
        <Corner
          icon="panel"
          label="Hide environment"
          hotkey="⌥⌘B"
          onClick={toggleSide}
        />
      </span>
      {chat.folder && (
        <Place
          icon="folder"
          label={
            chat.folder === usual
              ? tilde(usual, home)
              : folderName(chat.from || chat.folder, home)
          }
          title={
            canReveal
              ? `Show ${tilde(chat.folder, home)} in ${windows ? "File Explorer" : "Finder"}`
              : tilde(chat.folder, home)
          }
          onClick={canReveal ? () => reveal(chat.id) : undefined}
        />
      )}
      {branch && <Place icon="branch" label={branch} title={branch} />}
      {changed > 0 && (
        <Place
          icon="changes"
          label={filesChanged(changed)}
          onClick={() => showPanel("changes")}
        />
      )}
    </>
  );
}

// Place is a line of the list, which opens what it's about if it can.
function Place({
  icon,
  label,
  title,
  onClick,
}: {
  icon: string;
  label: string;
  title?: string;
  onClick?: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      disabled={!onClick}
      onClick={onClick}
      className="flex h-7 w-full min-w-0 items-center gap-2.5 rounded-[14px] px-3.5 text-left hover:enabled:bg-hover disabled:opacity-100"
    >
      <span className="grid w-4 shrink-0 place-items-center text-muted">
        <Icon name={icon} size={13} />
      </span>
      <span className="truncate">{label}</span>
    </button>
  );
}

// Side is the panel, as wide as the person drags it, or in the chat's place.
// Its top moves the window, as the rest of the window's top does.
export function Side() {
  const chat = useStore(withPanel);
  const panel = useStore((s) => s.panel);
  const reply = useStore((s) => s.reply);
  const wide = useStore((s) => s.wide);
  const [api, setAPI] = useState(
    () => (localStorage.getItem(apiKey) ?? "ollama") as API,
  );
  const [width, setWidth] = useState(
    () => Number(localStorage.getItem(widthKey)) || 440,
  );
  const box = useRef<HTMLElement>(null);
  if (!chat) return null;
  return (
    <aside
      ref={box}
      data-find
      aria-label="Panel"
      className={`relative z-10 flex min-w-0 pt-1.5 pr-2 pb-2 in-[[data-covered]]:pt-(--bar) ${wide ? "flex-1 pl-[calc(var(--edge)+8px)]" : "w-(--width) max-w-[calc(100%-420px)] shrink-0 @max-[780px]:w-auto @max-[780px]:max-w-none @max-[780px]:flex-1 @max-[780px]:pl-[calc(var(--edge)+8px)]"}`}
      style={{ "--width": `${width}px` } as CSSProperties}
    >
      {!wide && (
        <div
          className="absolute inset-y-5 -left-1 z-10 w-2 cursor-col-resize touch-none"
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (!e.buttons) return;
            const right = box.current!.getBoundingClientRect().right;
            setWidth(Math.max(320, right - e.clientX));
          }}
          onPointerUp={() => localStorage.setItem(widthKey, String(width))}
        />
      )}
      <div className="float flex min-w-0 flex-1 origin-top-right animate-grow flex-col overflow-hidden rounded-[18px]">
        <div
          className="flex shrink-0 items-center gap-1 px-2 pt-1 pb-2"
          {...drag}
        >
          {panel === "request" ? (
            <div className="flex flex-1 pt-1 pl-1">
              <Choice
                label="API"
                options={apis}
                value={api}
                onChange={(api) => {
                  localStorage.setItem(apiKey, api);
                  setAPI(api);
                }}
              />
            </div>
          ) : (
            <span className="pointer-events-none flex-1 pl-2 text-[13px] font-semibold">
              Changes
            </span>
          )}
          <PanelButton
            icon={
              wide
                ? "arrow.down.right.and.arrow.up.left"
                : "arrow.up.left.and.arrow.down.right"
            }
            label={wide ? "Beside the chat" : "Fill the window"}
            onClick={() => widen(!wide)}
          />
          <PanelButton
            icon="xmark"
            label="Close"
            onClick={() => showPanel(null)}
          />
        </div>
        {panel === "request" ? (
          <Request chat={chat.id} block={reply!} api={api} />
        ) : (
          <Files key={chat.id} chat={chat} />
        )}
      </div>
    </aside>
  );
}

const apiKey = "api";
const apis = { ollama: "Ollama", openai: "OpenAI", anthropic: "Anthropic" };
type API = keyof typeof apis;

// Request is a reply's request as one of the APIs takes it. What was asked for
// last stays until the next is here, so nothing flashes.
function Request({
  chat,
  block,
  api,
}: {
  chat: string;
  block: string;
  api: API;
}) {
  const [code, setCode] = useState<Code>();
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let gone = false;
    call<Code>("chat.request", { id: chat, block, api })
      .then((c) => {
        if (gone) return;
        setCode(c);
        setProblem("");
      })
      .catch((err) => !gone && setProblem(String(err?.message ?? err)));
    return () => {
      gone = true;
    };
  }, [chat, block, api]);
  const shown = useMemo(() => brief(code?.body ?? ""), [code]);
  if (problem)
    return <div className="px-4 pt-1 text-[13px] text-muted">{problem}</div>;
  if (!code) return null;
  return (
    <>
      <div className="flex shrink-0 items-center gap-2 pr-2 pb-1.5 pl-4 font-mono text-[12px]">
        <span className="min-w-0 flex-1 truncate text-muted select-text">
          <span className="text-ink">POST</span> {code.url}
        </span>
        <CopyButton text={code.body} />
      </div>
      <div className="md min-h-0 flex-1 overflow-y-auto" key={code.url + block}>
        <pre className="overflow-visible rounded-none border-0 bg-transparent px-4 pt-1 pb-4 whitespace-pre-wrap [overflow-wrap:anywhere]">
          <code className="text-[12px]/[18px]">
            {shown.length > 100_000 ? (
              shown
            ) : (
              <Highlight code={shown} language="json" />
            )}
          </code>
        </pre>
      </div>
    </>
  );
}

// brief is a request with only the start of its pictures. Copying it has them
// whole.
const brief = (body: string) =>
  body.replace(
    /"(data:[^",]{1,60},)?([A-Za-z0-9+/]{300,}={0,2})"/g,
    (_, type = "", data: string) =>
      `"${type}${data.slice(0, 24)}\u2026 (${gigabytes(data.length * 0.75)})"`,
  );

function PanelButton({
  icon,
  label,
  onClick,
}: {
  icon: string;
  label: string;
  onClick(): void;
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
      className="grid size-7 place-items-center rounded-full text-muted hover:bg-hover hover:text-ink"
    >
      <Icon name={icon} size={11} weight="medium" />
    </button>
  );
}

// filesChanged says how many files changed.
export const filesChanged = (n: number) =>
  `${n} ${n === 1 ? "file" : "files"} changed`;

function Files({ chat }: { chat: Summary }) {
  // A reply says what it changed. What the chat did is asked for.
  const reply = useStore((s) => s.reply);
  const its = useStore(
    (s) => s.open?.blocks.find((b) => b.id === reply)?.changes,
  );
  const [every, setEvery] = useState<Changed[]>();
  const files = reply ? (its ?? []) : every;
  const [all, setAll] = useState(false);
  // Something other than the chat may change the folder, so it's looked at
  // again when the person comes back to the window.
  const [looks, look] = useState(0);
  useEffect(() => {
    const again = () => look((n) => n + 1);
    window.addEventListener("focus", again);
    return () => window.removeEventListener("focus", again);
  }, []);

  // The chat tells of every step it takes, so it's looked at again a moment
  // after each.
  useEffect(() => {
    let gone = false;
    const wait = setTimeout(
      () =>
        call<Changed[]>("chat.changes", { id: chat.id })
          .then((c) => !gone && setEvery(c))
          .catch(() => {}),
      every ? 200 : 0,
    );
    return () => {
      gone = true;
      clearTimeout(wait);
    };
  }, [chat, looks]);

  if (!files) return null;
  if (!files.length) {
    return (
      <div className="flex flex-1 animate-fade flex-col items-center justify-center px-8 pb-24 text-center">
        <span className="text-muted">
          <Icon name="changes" size={22} />
        </span>
        <div className="mt-2.5 text-[16px] font-semibold">No changes</div>
        <div className="mt-1 text-[13px] text-muted">
          Changed files appear here.
        </div>
      </div>
    );
  }
  const shown = all ? files : files.slice(0, 30);
  return (
    <>
      <div className="flex h-8 shrink-0 items-center gap-2 px-4 pb-1 text-[13px]">
        <span className="font-medium">{filesChanged(files.length)}</span>
        <Total files={files} />
        {reply && (
          <button
            type="button"
            onClick={() => showPanel("changes")}
            className="ml-auto rounded-[7px] px-2 py-1 text-muted hover:bg-hover hover:text-ink"
          >
            Show all
          </button>
        )}
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto pb-4 [&::-webkit-scrollbar]:w-0">
        {shown.map((f) => (
          <FileDiff
            key={`${f.folder}/${f.path}`}
            chat={chat}
            file={f}
            folded={files.length > 8}
          />
        ))}
        {files.length > shown.length && (
          <button
            type="button"
            onClick={() => setAll(true)}
            className="mx-2 mt-2 rounded-[7px] px-2 py-1 text-[13px] text-muted hover:bg-hover hover:text-ink"
          >
            Show all {files.length}
          </button>
        )}
      </div>
    </>
  );
}

// Total is how many lines the files added and removed together.
function Total({ files }: { files: Changed[] }) {
  if (files.length < 2) return null;
  const sum = (k: "added" | "removed") => files.reduce((n, f) => n + f[k], 0);
  return <Counts added={sum("added")} removed={sum("removed")} />;
}

// Counts are how many lines were added and removed.
export function Counts({ added, removed }: { added: number; removed: number }) {
  return (
    <span className="shrink-0 text-[12.5px] tabular-nums">
      {added > 0 && <span className="text-green">+{added}</span>}
      {added > 0 && removed > 0 && " "}
      {removed > 0 && <span className="text-red">−{removed}</span>}
    </span>
  );
}

// FileDiff is a file that changed: its name, which stays at the top while its
// lines scroll under it, and the lines that changed.
function FileDiff({
  chat,
  file: f,
  folded,
}: {
  chat: Summary;
  file: Changed;
  folded: boolean;
}) {
  const [open, setOpen] = useState(!folded);
  const canReveal = useStore((s) => s.app?.host.reveal);
  // folder.reveal only accepts paths inside the chat's folder.
  const outside =
    f.path.startsWith("/") || (windows && /^[a-z]:\//i.test(f.path));
  const at = f.path.lastIndexOf("/") + 1;
  return (
    <div className="group">
      <div className="sticky top-0 z-[1] flex items-center border-y border-line bg-(--color-float)">
        <button
          type="button"
          data-row
          title={f.path}
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="flex h-9 min-w-0 flex-1 items-center gap-2 px-4 text-left text-[13px]"
        >
          <span className="text-subtle">
            <Icon
              name={open ? "chevron.down" : "chevron.right"}
              size={8.5}
              weight="semibold"
            />
          </span>
          <span className="flex min-w-0">
            <span className="truncate text-muted">{f.path.slice(0, at)}</span>
            <span
              className={`shrink-0 font-medium ${f.state === "deleted" ? "line-through" : ""}`}
            >
              {f.path.slice(at)}
            </span>
          </span>
          {f.state && (
            <span className="text-[12px] text-muted">
              {f.state === "new" ? "New" : "Deleted"}
            </span>
          )}
        </button>
        {canReveal && !outside && f.state !== "deleted" && (
          <button
            type="button"
            title={windows ? "Show in File Explorer" : "Show in Finder"}
            aria-label={windows ? "Show in File Explorer" : "Show in Finder"}
            onClick={() => reveal(chat.id, f.path)}
            className="grid size-6 place-items-center rounded-[6px] text-muted opacity-0 group-hover:opacity-100 hover:bg-active hover:text-ink focus-visible:opacity-100"
          >
            <Icon name="folder" size={11.5} />
          </button>
        )}
        <span className="pr-4 pl-2">
          <Counts added={f.added} removed={f.removed} />
        </span>
      </div>
      {open && <Diff patch={f.patch ?? ""} />}
    </div>
  );
}

type Line = { mark: string; text: string; number?: number };

// lines are a patch's lines, with their numbers in the file, as it is now or,
// for one that's gone, as it was. A gap between them is a line with no mark.
function lines(patch: string): Line[] {
  const out: Line[] = [];
  let was = 0;
  let now = 0;
  for (const line of patch.replace(/\n$/, "").split("\n")) {
    const hunk = /^@@ -(\d+)\S* \+(\d+)/.exec(line);
    if (hunk) {
      was = Number(hunk[1]);
      now = Number(hunk[2]);
      if (out.length) out.push({ mark: "", text: "" });
      continue;
    }
    // Before the first hunk are the file's names.
    if (!now && !was && /^(---|\+\+\+) /.test(line)) continue;
    const mark = line[0] ?? " ";
    const number = mark === "-" ? was : now;
    if (mark !== "+") was++;
    if (mark !== "-") now++;
    out.push({ mark, text: line.slice(1), number });
  }
  return out;
}

// maxLines is how many of a file's lines show until the rest are asked for.
const maxLines = 400;

// Diff is a patch, with what was added in green and what was removed in red.
export function Diff({ patch }: { patch: string }) {
  const [all, setAll] = useState(false);
  if (!patch) return null;
  if (!/^@@/m.test(patch)) {
    return <div className="px-3 py-2.5 text-[13px] text-muted">{patch}</div>;
  }
  const every = lines(patch);
  const some = all ? every : every.slice(0, maxLines);
  return (
    <div className="py-1 font-mono text-[12px] leading-[19px] select-text">
      {some.map((l, i) =>
        l.mark ? (
          <div
            key={i}
            className={`flex pr-4 ${l.mark === "+" ? "bg-green-bg" : l.mark === "-" ? "bg-red-bg" : ""}`}
          >
            <span className="w-10 shrink-0 pr-2.5 text-right text-subtle select-none">
              {l.number}
            </span>
            <span
              className={`w-3.5 shrink-0 select-none ${l.mark === "+" ? "text-green" : l.mark === "-" ? "text-red" : ""}`}
            >
              {l.mark}
            </span>
            <span className="min-w-0 flex-1 [overflow-wrap:anywhere] whitespace-pre-wrap">
              {l.text || " "}
            </span>
          </div>
        ) : (
          <div key={i} className="my-1 h-px bg-line" />
        ),
      )}
      {every.length > some.length && (
        <button
          type="button"
          onClick={() => setAll(true)}
          className="mx-3 my-1.5 font-sans text-[12.5px] text-muted hover:text-ink"
        >
          Show {every.length - some.length} more lines
        </button>
      )}
    </div>
  );
}
