import {
  useEffect,
  useRef,
  useState,
  type MouseEvent,
  type ReactNode,
} from "react";
import { windows } from "./bridge";
import { Markdown } from "./Markdown";
import { Ask, type Answer } from "./Ask";
import {
  approve,
  landed,
  openURL,
  send,
  setPrefs,
  signIn,
  useKept,
  useStore,
} from "./store";
import type { Attached, Block, Review, Summary } from "./types";
import { FileTile, Icon, Pill, ago, base, isCloud, modelName } from "./ui";

// How a transcript looks: the person's messages in blue
// bubbles on the right, Ollama's replies in gray bubbles on the left, each
// call as one line, and a card for a call that waits for the person.

export function Thread({
  chat,
  blocks,
  working,
}: {
  chat: Summary;
  blocks: Block[];
  working: boolean;
}) {
  // A block new to the page arrives, springing up from its corner; a chat
  // opened shows as it is.
  // A message held in the chat until it was sent is there already.
  const shown = useRef({ chat: "", ids: new Set<string>() });
  if (shown.current.chat !== chat.id) {
    shown.current = { chat: chat.id, ids: new Set(blocks.map((b) => b.id)) };
  }
  for (const b of blocks) if (landed.has(b.id)) shown.current.ids.add(b.id);
  const last = blocks[blocks.length - 1];
  // What already says Ollama is at work: words coming in, its thinking
  // once it's long enough to say so, or a call running or waiting.
  // With none of those, the dots do, after a moment, so they don't flash
  // between one step and the next.
  const thinkingLong = useAfter(
    last?.time,
    thinkingWait,
    working && last?.kind === "thinking",
  );
  const busy =
    !!last &&
    ((last.kind === "text" && !!last.text?.trim()) ||
      (last.kind === "thinking" && thinkingLong) ||
      (last.kind === "tool" &&
        (last.state === "running" || last.state === "waiting")));
  // The latest message, if what went wrong after it is the last thing in
  // the chat, so its card can offer to send it again.
  const failed = blocks.findLastIndex((b) => b.kind === "error");
  const retry =
    !working &&
    failed >= 0 &&
    blocks.slice(failed + 1).every((b) => b.kind === "end")
      ? blocks.findLast((b, i) => i < failed && b.kind === "user")?.text
      : undefined;
  // A reply's model and time show while the pointer is on the reply: on
  // any of what Ollama did in that turn, or on them. ends maps each of
  // those to the end that closes its turn. Crossing the gap between them
  // doesn't hide them.
  const [hot, setHot] = useState("");
  const leave = useRef(0);
  const ends = new Map<string, string>();
  let end = "";
  for (let i = blocks.length - 1; i >= 0; i--) {
    if (blocks[i].kind === "end") end = blocks[i].id;
    if (blocks[i].kind === "user") end = "";
    else if (end) ends.set(blocks[i].id, end);
  }
  // The calls a reply made one after another gather into one line that
  // opens into them, as Claude Code's do, and the line says what the
  // latest is doing while it runs, so nothing moves as calls come and go.
  // Thinking, unless it's shown, is left out of the way. Only a call
  // waiting on the person stands alone, as a card.
  const thinking = useStore((s) => s.thinking);
  type Item = { at: number; blocks: Block[]; steps: boolean };
  const items: Item[] = [];
  blocks.forEach((b, at) => {
    const step =
      (b.kind === "tool" && b.state !== "waiting") ||
      (b.kind === "thinking" && !thinking && !(working && b === last));
    const prev = items[items.length - 1];
    if (step && prev?.steps) prev.blocks.push(b);
    else items.push({ at, blocks: [b], steps: step });
  });
  const point = (e: MouseEvent) => {
    const id = (e.target as HTMLElement).closest<HTMLElement>("[data-block]")
      ?.dataset.block;
    const next = (id && ends.get(id)) || "";
    clearTimeout(leave.current);
    if (next) setHot(next);
    else leave.current = window.setTimeout(() => setHot(""), 200);
  };
  return (
    <div
      className="flex flex-col gap-4"
      onMouseOver={point}
      onMouseLeave={() => {
        clearTimeout(leave.current);
        leave.current = window.setTimeout(() => setHot(""), 200);
      }}
    >
      {/* A message and its reply sit 16px apart, and each turn starts
          32px below the last. */}
      {items.map(({ at, blocks: these, steps }) => {
        const b = these[0];
        const calls = these.filter((x) => x.kind === "tool");
        return (
          <div
            key={b.id}
            data-block={b.id}
            className={`contents ${b.kind === "user" && at > 0 ? "[&>*]:mt-4" : ""} ${shown.current.ids.has(b.id) ? "" : "[&>*]:origin-bottom-left [&>*]:animate-arrive"}`}
          >
            {!steps ? (
              <BlockView
                chat={chat}
                block={b}
                live={working && b === last}
                until={blocks[at + 1]?.time}
                hot={hot === b.id}
                retry={b === blocks[failed] ? retry : undefined}
              />
            ) : calls.length ? (
              <Steps blocks={calls} />
            ) : null}
          </div>
        );
      })}
      {working && !busy && <Typing later />}
    </div>
  );
}

// Sent is a message the person sent: the images and files it came with,
// then what they wrote, on the right. One image shows as large as a
// bubble; several, as squares.
export function Sent({
  text,
  files = [],
}: {
  text?: string;
  files?: Attached[];
}) {
  const images = files.filter((f) => f.thumb);
  const others = files.filter((f) => !f.thumb);
  return (
    <div className="flex flex-col items-end gap-1.5">
      {images.length > 0 && (
        <div className="flex max-w-[560px] flex-wrap justify-end gap-1.5">
          {images.map((f, i) => (
            <img
              key={i}
              src={f.thumb}
              alt={f.name}
              title={f.name}
              className={`rounded-[18px] border border-line object-cover ${images.length === 1 ? "max-h-[260px] max-w-[300px]" : "size-[132px]"}`}
            />
          ))}
        </div>
      )}
      {others.length > 0 && (
        <div className="flex max-w-[560px] flex-wrap justify-end gap-1.5">
          {others.map((f, i) => (
            <FileTile key={i} file={f} />
          ))}
        </div>
      )}
      {text?.trim() && <UserBubble>{text}</UserBubble>}
    </div>
  );
}

// UserBubble is the person's message, in a blue bubble on the right. A
// bubble's corners are half a line's height, so one of a line is a pill.
export function UserBubble({ children }: { children: ReactNode }) {
  return (
    <div className="flex flex-col items-end gap-1">
      <div className="max-w-[560px] rounded-[22px] bg-mine px-4 py-2.5 text-[15px] leading-6 [overflow-wrap:anywhere] whitespace-pre-wrap text-white select-text">
        {children}
      </div>
    </div>
  );
}

// Bubble is what Ollama says, in a grey bubble on the left. Lines stay
// short enough to read easily.
export function Bubble({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`w-fit max-w-[640px] rounded-[22px] bg-bubble px-4 py-2.5 text-[15px] leading-6 [overflow-wrap:anywhere] text-ink select-text ${className}`}
    >
      {children}
    </div>
  );
}

export function Separator({ children }: { children: ReactNode }) {
  return (
    <div className="pt-3.5 pb-1 text-center text-[12px] text-muted">
      {children}
    </div>
  );
}

// Typing is three dots that say Ollama is at work. later shows them only
// after half a second, so a short wait between steps doesn't flash them.
export function Typing({ later }: { later?: boolean }) {
  return (
    <div
      className={`flex h-8 w-fit items-center gap-1 rounded-full bg-bubble px-3 ${later ? "[animation:fade_0.25s_ease-out_0.5s_both]" : ""}`}
      aria-label="Ollama is typing"
    >
      {[0, 0.18, 0.36].map((delay) => (
        <span
          key={delay}
          className="size-1.5 animate-typing rounded-full bg-muted"
          style={{ animationDelay: `${delay}s` }}
        />
      ))}
    </div>
  );
}

function BlockView({
  chat,
  block: b,
  live,
  until,
  hot,
  retry,
}: {
  chat: Summary;
  block: Block;
  // live says the block is what the model is writing now, until when the
  // next block began, and hot that the pointer is on the reply an end
  // block closes.
  live?: boolean;
  until?: number;
  hot?: boolean;
  retry?: string;
}) {
  switch (b.kind) {
    case "user":
      return <Sent text={b.text} files={b.files} />;
    case "text":
      return b.text?.trim() ? (
        <Bubble>
          <Markdown text={b.text} live={live} />
        </Bubble>
      ) : null;
    case "error":
      return b.problem ? (
        <ProblemCard problem={b.problem} retry={retry} />
      ) : (
        <div className="text-[14px] text-red select-text">
          Something went wrong: {b.text}
        </div>
      );
    case "end":
      // When the reply was takes no room: it shows in the gap under it,
      // as long ago as a person would say, with the time on the pointer.
      return (
        <div className="relative -mt-4 h-0">
          <div
            title={b.time ? new Date(b.time).toLocaleString() : undefined}
            className={`absolute top-1.5 left-1 text-[11.5px] whitespace-nowrap text-muted ${hot ? "" : "opacity-0"}`}
          >
            {ago(b.time)}
          </div>
        </div>
      );
    case "tool":
      return <Approval chat={chat} block={b} />;
    case "thinking":
      return (
        <Thinking text={b.text ?? ""} from={b.time} until={until} live={live} />
      );
  }
}

// action says what a call does as it works, did once it's done, or
// couldn't do.
export function action(b: Block): ReactNode {
  if (b.state === "waiting") return askTitle(b);
  const file = " " + fileOf(b);
  const verbs: Record<string, [string, ReactNode]> = {
    // A search's query is long, so it shows where the search opens.
    web_search: ["Searching the web|Searched the web|search the web", ""],
    web_fetch: ["Reading|Read|read", ` ${site(b)}`],
    read: ["Reading|Read|read", file],
    write: ["Saving|Saved|save", file],
    edit: ["Changing|Changed|change", file],
    skill: [
      "Using the skill|Used the skill|use the skill",
      ` ${arg(b, "name")}`,
    ],
    bash: [
      "Running|Ran|run",
      <>
        {" "}
        <code>{arg(b, "command").split("\n")[0]}</code>
      </>,
    ],
  };
  const v = verbs[(b.name ?? "").toLowerCase()];
  if (!v) return b.name;
  const [doing, did, doo] = v[0].split("|");
  const what = v[1];
  switch (b.state) {
    case "done":
      return (
        <>
          {did}
          {what}
        </>
      );
    case "failed":
      return (
        <>
          Couldn't {doo}
          {what}
        </>
      );
    case "denied":
    case "skipped":
      return (
        <>
          Didn't {doo}
          {what}
        </>
      );
  }
  return (
    <>
      <span className="shimmer">{doing}</span>
      {what}
    </>
  );
}

function askTitle(b: Block): string {
  switch ((b.name ?? "").toLowerCase()) {
    case "web_search":
      return "Search the web";
    case "web_fetch":
      return "Read " + site(b);
    case "bash":
      return "Run a command";
    case "read":
      return "Read " + fileOf(b);
    case "write":
      return "Save " + fileOf(b);
    case "edit":
      return "Change " + fileOf(b);
    case "skill":
      return "Use the skill " + arg(b, "name");
  }
  return "Use " + b.name;
}

// alwaysLabel says what allowing a call from now on covers, as ollama run
// does.
function alwaysLabel(b: Block): string {
  switch ((b.name ?? "").toLowerCase()) {
    case "bash":
      return "Always allow this command";
    case "read":
    case "write":
    case "edit":
      return "Always allow for this file";
    case "skill":
      return "Always allow this skill";
    case "web_search":
      return "Always allow web searches";
    case "web_fetch":
      return "Always allow web pages";
  }
  return "Always allow";
}

export function askDetail(b: Block): string {
  switch ((b.name ?? "").toLowerCase()) {
    case "web_search":
      return arg(b, "query");
    case "web_fetch":
      return arg(b, "url");
    case "bash":
      return arg(b, "command");
    case "read":
      return arg(b, "path");
    case "skill":
      return arg(b, "name");
    case "write":
      return excerpt(arg(b, "content"));
    case "edit": {
      const edits = (b.args?.edits as Record<string, string>[]) ?? [];
      const lines = (s = "", mark: string) =>
        s.split("\n").map((l) => mark + l);
      return excerpt(
        edits
          .map((e) =>
            [...lines(e.old_text, "- "), ...lines(e.new_text, "+ ")].join("\n"),
          )
          .join("\n\n"),
      );
    }
  }
  return excerpt(JSON.stringify(b.args ?? {}, null, 2));
}

export function reviewText(r: Review): string {
  const outcome: Record<string, string> = {
    allow: "Allowed",
    deny: "Denied",
    unavailable: "Needs confirmation",
  };
  const grade = [
    outcome[r.outcome],
    r.risk_level && r.risk_level + " risk",
    r.user_authorization && r.user_authorization + " authorization",
  ].filter(Boolean);
  return grade.join(" · ") + " — " + r.rationale;
}

const arg = (b: Block, k: string) =>
  typeof b.args?.[k] === "string" ? (b.args[k] as string) : "";
const fileOf = (b: Block) => base(arg(b, "path"));
// site is the site a web_fetch call reads, by its name: "ollama.com".
const site = (b: Block) => host(arg(b, "url")) || "a web page";
const excerpt = (s: string) => (s.length > 2000 ? s.slice(0, 2000) + "\n…" : s);

// Approval asks the person about a call that waits: a command or a file
// change, with the chat it's for and what auto review said.
export function Approval({ chat, block: b }: { chat: Summary; block: Block }) {
  return (
    <div
      data-approval={b.id}
      className="w-full max-w-[620px] rounded-[14px] border border-line bg-page p-3.5"
    >
      <div className="flex items-center gap-2 text-[13.5px] font-semibold">
        <Icon name="hand.raised" size={13.5} weight="semibold" />
        <span>{askTitle(b)}</span>
      </div>
      <div className="mt-1 text-[12.5px] text-muted">
        For the chat “{chat.title}”
      </div>
      <div className="mt-2.5 max-h-[220px] overflow-y-auto rounded-lg bg-hover p-2.5 font-mono text-[12px] leading-normal [overflow-wrap:anywhere] whitespace-pre-wrap select-text">
        {askDetail(b)}
      </div>
      {b.review && (
        <div className="mt-1 text-[12.5px] text-muted">
          {reviewText(b.review)}
        </div>
      )}
      <div className="mt-3 flex justify-end gap-2">
        <Pill onClick={() => approve(chat.id, b.id, false)}>Don't allow</Pill>
        {b.scoped && (
          <Pill onClick={() => approve(chat.id, b.id, true, true)}>
            {alwaysLabel(b)}
          </Pill>
        )}
        <Pill primary onClick={() => approve(chat.id, b.id, true)}>
          Allow once
        </Pill>
      </div>
    </div>
  );
}

// ProblemCard is a turn that failed for a reason the person can fix, such
// as signing in to use a cloud model, asked as Ask asks. On the latest
// one, its answers fix it: sign in, or use a model here instead, and then
// try the message again.
function ProblemCard({
  problem,
  retry,
}: {
  problem: NonNullable<Block["problem"]>;
  retry?: string;
}) {
  const signedIn = useStore((s) => s.account?.signedIn);
  const model = useStore((s) => s.app?.prefs.model ?? "");
  const [models] = useKept("models");
  const signin = problem.kind === "signin";
  const local = models?.models.find((m) => !m.cloud && m.installed);
  const fixed = signin ? !!signedIn || !isCloud(model) : !isCloud(model);
  const answers: Answer[] = [];
  if (retry && fixed) {
    answers.push({
      label: "Try again",
      note: `With ${modelName(model)}`,
      onPick: () => send(retry),
    });
  } else if (retry) {
    if (signin) {
      answers.push({
        label: problem.link || "Sign in",
        onPick: () => signIn(),
      });
    } else if (problem.url && problem.link) {
      const url = problem.url;
      answers.push({ label: problem.link, onPick: () => openURL(url) });
    }
    if (local) {
      answers.push({
        label: `Use ${modelName(local.name)}`,
        note: `Runs on your ${windows ? "PC" : "Mac"}`,
        onPick: () => setPrefs({ model: local.name, effort: "" }),
      });
    }
    if (!signin)
      answers.push({ label: "Try again", onPick: () => send(retry) });
  }
  return (
    <Ask
      icon={signin ? "person.crop.circle" : "cloud"}
      title={problem.title}
      detail={problem.detail}
      answers={answers}
    />
  );
}

// Thinking is what a thinking model thinks before it answers. While it
// thinks, a line says so, shimmering, with the seconds so far, once it has
// thought for a second: a short thought doesn't flash a line that goes
// at once. After, it says how long it thought. Either opens to show the
// thinking itself.
function Thinking({
  text,
  from = 0,
  until,
  live,
}: {
  text: string;
  from?: number;
  until?: number;
  live?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const now = useNow(!!live);
  const long = useAfter(from, thinkingWait, !!live);
  // Hidden, a model thinking still says so, but not what it thinks.
  const shown = useStore((s) => s.thinking);
  if (live ? !long : !shown || !text.trim()) return null;
  const secs = from
    ? Math.max(0, Math.round(((live ? now : (until ?? from)) - from) / 1000))
    : 0;
  const label = live ? "Thinking" : secs ? `Thought for ${secs}s` : "Thought";
  return (
    <div className="my-2 flex flex-col items-start gap-2.5">
      <button
        type="button"
        aria-expanded={open}
        disabled={!shown}
        onClick={() => setOpen(!open)}
        className="inline-flex items-center gap-1.5 text-[15px] leading-6 text-muted hover:enabled:text-ink"
      >
        <span className={live ? "shimmer" : ""}>{label}</span>
        {live && secs > 0 && <span className="tabular-nums">{secs}s</span>}
        {shown && (
          <Icon
            name={open ? "chevron.down" : "chevron.right"}
            size={9}
            weight="semibold"
          />
        )}
      </button>
      {open && shown && (
        <div className="max-h-[260px] max-w-[640px] overflow-y-auto border-l-2 border-line pl-3 text-[13.5px] leading-[1.55] whitespace-pre-wrap text-muted select-text">
          {text.trim() || "…"}
        </div>
      )}
    </div>
  );
}

// thinkingWait is how long a model thinks before a line says so.
const thinkingWait = 1000;

// useAfter says whether ms have passed since from, while on.
function useAfter(from: number | undefined, ms: number, on: boolean) {
  const [start] = useState(Date.now);
  const at = (from || start) + ms;
  const [, tick] = useState(0);
  useEffect(() => {
    if (!on) return;
    const left = at - Date.now();
    if (left <= 0) return;
    const t = setTimeout(() => tick((n) => n + 1), left);
    return () => clearTimeout(t);
  }, [on, at]);
  return on && Date.now() >= at;
}

// useNow is the time, a second at a time while on.
function useNow(on: boolean) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!on) return;
    setNow(Date.now());
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [on]);
  return now;
}

// Steps are calls a reply made one after another, as one grey line, as
// Claude Code's are. While one runs the line says what it's doing; after,
// what they did. It opens to what each printed and what review said.
function Steps({ blocks }: { blocks: Block[] }) {
  const [open, setOpen] = useState(false);
  const running = blocks.filter((b) => b.state === "running");
  const now = running[running.length - 1];
  const one = blocks.length === 1 ? blocks[0] : undefined;
  const more = one ? hasMore(one) : true;
  return (
    <div className="my-2 flex min-w-0 flex-col items-start gap-2.5">
      <button
        type="button"
        disabled={!more}
        aria-expanded={more ? open : undefined}
        onClick={() => setOpen(!open)}
        className="inline-flex max-w-full items-center gap-1.5 text-[15px] leading-6 text-muted hover:enabled:text-ink"
      >
        <span className={`truncate ${chips}`}>
          {now ? (
            <>
              {action(now)}
              {running.length > 1 && ` and ${running.length - 1} more`}
            </>
          ) : one ? (
            action(one)
          ) : (
            summary(blocks)
          )}
        </span>
        {more && (
          <Icon
            name={open ? "chevron.down" : "chevron.right"}
            size={9}
            weight="semibold"
          />
        )}
      </button>
      {open &&
        (one ? (
          <StepDetail block={one} />
        ) : (
          <div className="ml-1 flex w-full max-w-[640px] flex-col border-l-2 border-line pl-3.5">
            {blocks.map((b) => (
              <Step key={b.id} block={b} />
            ))}
          </div>
        ))}
    </div>
  );
}

const chips =
  "[&_code]:rounded-[5px] [&_code]:bg-hover [&_code]:px-[5px] [&_code]:py-px [&_code]:font-mono [&_code]:text-[13px]";

// printed is what a call printed, if it printed something.
const printed = (b: Block) => {
  const out = b.output?.trim() ?? "";
  return out === "(no output)" ? "" : out;
};

// hasMore says a call has something to show when opened.
const hasMore = (b: Block) => !!printed(b) || !!b.patch || !!b.review;

// Step is a call in an opened line, as a line of its own along the rule
// at the left, in the grey of its state, as Claude Code's are. It opens
// to what it changed, printed or found.
function Step({ block: b }: { block: Block }) {
  const [open, setOpen] = useState(false);
  const more = hasMore(b);
  const tone =
    b.state === "failed"
      ? "text-red"
      : b.state === "denied" || b.state === "skipped"
        ? "text-subtle"
        : "text-muted";
  return (
    <div className="flex min-w-0 flex-col items-start">
      <button
        type="button"
        disabled={!more}
        aria-expanded={more ? open : undefined}
        onClick={() => setOpen(!open)}
        className={`inline-flex max-w-full items-center gap-1.5 py-[3px] text-left text-[14px] leading-6 ${tone} hover:enabled:text-ink`}
      >
        <span className={`truncate ${chips} [&_code]:text-[12.5px]`}>
          {action(b)}
          {query(b) && <span className="text-subtle"> “{query(b)}”</span>}
        </span>
        {more && (
          <Icon
            name={open ? "chevron.down" : "chevron.right"}
            size={8}
            weight="semibold"
          />
        )}
      </button>
      {open && <StepDetail block={b} inList className="mt-1 mb-2.5" />}
    </div>
  );
}

// StepDetail is what a call did: the change it made to a file, in green
// and red, or what it printed, and what review said of it. What the web
// gave shows as the pages it came from, which open in the browser.
function StepDetail({
  block: b,
  inList,
  className = "",
}: {
  block: Block;
  inList?: boolean;
  className?: string;
}) {
  const output = printed(b);
  const pages = sources(b);
  const box =
    "m-0 max-h-[260px] w-full overflow-auto rounded-[10px] bg-hover px-3 py-2.5 font-mono text-[12px] leading-[1.55] whitespace-pre-wrap select-text";
  return (
    <div className={`flex w-full max-w-[640px] flex-col gap-2 ${className}`}>
      {b.review && (
        <div className="text-[12.5px] text-muted">{reviewText(b.review)}</div>
      )}
      {pages ? (
        <Sources pages={pages} query={inList ? "" : query(b)} />
      ) : b.patch ? (
        <pre className={box}>
          {b.patch.split("\n").map((line, i) => (
            <span
              key={i}
              className={
                line.startsWith("+") && !line.startsWith("+++")
                  ? "text-green"
                  : line.startsWith("-") && !line.startsWith("---")
                    ? "text-red"
                    : ""
              }
            >
              {line + "\n"}
            </span>
          ))}
        </pre>
      ) : (
        output && <pre className={box}>{output}</pre>
      )}
    </div>
  );
}

type Page = { title: string; url: string };

// query is what a web search looked for.
const query = (b: Block) =>
  b.name?.toLowerCase() === "web_search" ? arg(b, "query") : "";

// sources are the pages a web call found or read, if it did. The agent's
// tools print them as text ("1. Title" then "URL: ..."); the Ollama app
// kept them as JSON, which may be cut short.
function sources(b: Block): Page[] | undefined {
  if (b.state !== "done" || !b.output) return;
  const out = b.output;
  const str = (s: string) => JSON.parse(s) as string;
  switch (b.name?.toLowerCase()) {
    case "web_search": {
      const pages = [
        ...[...out.matchAll(/^\d+\. (.*)\n +URL: (\S+)/gm)].map(
          ([, title, url]) => ({ title, url }),
        ),
        ...[
          ...out.matchAll(new RegExp(`"title":${json},"url":${json}`, "g")),
        ].map(([, title, url]) => ({ title: str(title), url: str(url) })),
      ];
      if (!pages.length) return;
      return pages.map((p) => ({ title: p.title || p.url, url: p.url }));
    }
    case "web_fetch": {
      const kept = new RegExp(`"title":${json}`).exec(out)?.[1];
      const title = /^Title: (.*)/.exec(out)?.[1] || (kept && str(kept));
      return [{ title: title || site(b), url: arg(b, "url") }];
    }
  }
}

// json matches a JSON string.
const json = String.raw`("(?:[^"\\]|\\.)*")`;

// Sources are pages from the web, a line each: the page's title and its
// site. A search's query heads them.
function Sources({ pages, query }: { pages: Page[]; query: string }) {
  return (
    <div className="flex w-full flex-col divide-y divide-line overflow-hidden rounded-[14px] border border-line text-[13.5px]">
      {query && (
        <div className="flex min-w-0 items-center gap-2.5 px-3.5 py-2.5 text-text2">
          <Icon name="magnifyingglass" size={12} />
          <span className="min-w-0 flex-1 truncate">{query}</span>
          <span className="shrink-0 text-[12.5px] text-muted tabular-nums">
            {pages.length} {pages.length === 1 ? "result" : "results"}
          </span>
        </div>
      )}
      <div className="flex flex-col py-1">
        {pages.map((p, i) => (
          <button
            key={i}
            type="button"
            title={p.url}
            onClick={() => openURL(p.url)}
            className="flex min-w-0 items-center gap-2.5 px-3.5 py-2 text-left hover:bg-hover"
          >
            <span className="text-muted">
              <Icon name="globe" size={12} />
            </span>
            <span className="min-w-0 flex-1 truncate text-ink">{p.title}</span>
            <span className="shrink-0 text-[12.5px] text-muted">
              {host(p.url)}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

const host = (url: string) => {
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return "";
  }
};

// summary says what calls did, by kind, in the order they first came,
// and how many didn't run or failed: "Ran 4 commands (1 didn't run), read
// 2 files".
function summary(blocks: Block[]): string {
  const kinds: [string, (n: number) => string][] = [];
  const count = new Map<string, number>();
  for (const b of blocks) {
    const k = kindOf(b.name);
    if (!count.has(k)) kinds.push([k, says[k]]);
    count.set(k, (count.get(k) ?? 0) + 1);
  }
  let text = kinds.map(([k, say]) => say(count.get(k)!)).join(", ");
  const skipped = blocks.filter(
    (b) => b.state === "denied" || b.state === "skipped",
  ).length;
  const failed = blocks.filter((b) => b.state === "failed").length;
  const notes = [
    skipped && `${skipped} didn't run`,
    failed && `${failed} failed`,
  ].filter(Boolean);
  if (notes.length) text += ` (${notes.join(", ")})`;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? "" : "s"}`;

const says: Record<string, (n: number) => string> = {
  command: (n) => `ran ${plural(n, "command")}`,
  read: (n) => `read ${plural(n, "file")}`,
  change: (n) => `changed ${plural(n, "file")}`,
  skill: (n) => `used ${plural(n, "skill")}`,
  web: (n) => (n === 1 ? "searched the web" : `searched the web ${n} times`),
  page: (n) => `read ${plural(n, "web page")}`,
  other: (n) => `used ${plural(n, "tool")}`,
};

function kindOf(name = ""): string {
  switch (name.toLowerCase()) {
    case "bash":
      return "command";
    case "read":
      return "read";
    case "write":
    case "edit":
      return "change";
    case "skill":
      return "skill";
    case "web_search":
      return "web";
    case "web_fetch":
      return "page";
  }
  return "other";
}
