import {
  Fragment,
  memo,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent,
  type ReactNode,
} from "react";
import { Guard } from "./Guard";
import { named } from "./Keys";
import { Markdown } from "./Markdown";
import { begun } from "./markup";
import { Layer, panel } from "./Menu";
import { Picture } from "./Picture";
import { messageDirection } from "./direction";
import { changed } from "./motion";
import { Counts, Diff, filesChanged } from "./Side";
import {
  agentMode,
  commandTo,
  again,
  approve,
  asks,
  editMessage,
  get,
  landed,
  openURL,
  pull,
  selectedModel,
  setOllama,
  showPanel,
  signIn,
  skipWeb,
  startEditing,
  toast,
  up,
  useKept,
  useStore,
  waiting,
} from "./store";
import type { Attached, Block, Changed, Review, Summary } from "./types";
import {
  Bar,
  CopyButton,
  FileTile,
  Icon,
  Pill,
  ago,
  amount,
  askCard,
  base,
  capital,
  duration,
  elapsed,
  isCloud,
  modelName,
  tilde,
  usePlace,
  when,
} from "./ui";

type Step = { block: Block; live?: boolean; ms?: number };

// Adjacent thoughts and calls share a line. Time each thought against the
// very next block, before leaving out anything the person won't see.
export function threadItems(
  blocks: Block[],
  thinking: boolean,
  working: boolean,
) {
  const items: { at: number; steps?: Step[] }[] = [];
  blocks.forEach((b, at) => {
    const step: Step = { block: b };
    if (b.kind === "thinking") {
      step.live = working && at === blocks.length - 1;
      if (!thinking || (!step.live && !b.text?.trim())) return;
      const next = blocks[at + 1];
      if (b.time && next?.time && next.kind !== "user" && next.time > b.time)
        step.ms = next.time - b.time;
    } else if (b.kind !== "tool" || b.state === "waiting") {
      if (b.kind !== "text" || b.text?.trim()) items.push({ at });
      return;
    }
    const prev = items.at(-1)?.steps;
    if (prev) prev.push(step);
    else items.push({ at, steps: [step] });
  });
  return items;
}

export function Thread({ chat, blocks }: { chat: Summary; blocks: Block[] }) {
  const id = chat.id;
  const working = chat.status === "working";
  const editing = useStore((s) => s.editing);
  // A block new to the page arrives, springing up from its corner; a chat
  // opened shows as it is.
  // A message held in the chat until it was sent is there already.
  const shown = useRef({ chat: "", ids: new Set<string>() });
  if (shown.current.chat !== id) {
    shown.current = { chat: id, ids: new Set(blocks.map((b) => b.id)) };
  }
  for (const b of blocks) {
    if (landed.has(`${id}:${b.id}`)) shown.current.ids.add(b.id);
  }
  const last = blocks[blocks.length - 1];
  // Show the dots when there's no visible thinking, text or call to show
  // that Ollama is working, or when the words stop for a while. Between
  // calls the dots wait a moment so they don't blink.
  const thinking = useStore((s) => s.thinking);
  const words = last?.kind === "text" ? (last.text ?? "") : "";
  const came = useRef({ words, at: Date.now() });
  if (came.current.words !== words) came.current = { words, at: Date.now() };
  const quiet = useAfter(came.current.at, quietWait, working && !!words);
  const running = blocks.some(
    (b) => b.kind === "tool" && b.state === "running" && !b.away,
  );
  const ran = useRef({ running, at: 0 });
  if (ran.current.running !== running)
    ran.current = { running, at: Date.now() };
  const rested = useAfter(ran.current.at || 1, stepWait, working && !running);
  const between = last?.kind === "tool" || last?.kind === "thinking";
  const busy =
    !!last &&
    ((begun(words) && !quiet) ||
      (last.kind === "thinking" && thinking) ||
      running ||
      (between && !rested) ||
      ((last.kind === "notice" || last.kind === "tool") &&
        last.state === "waiting"));
  // The latest message, if what went wrong after it is the last thing in
  // the chat, so its card can offer to try it again.
  const failed = blocks.findLastIndex((b) => b.kind === "error");
  const retry =
    !working &&
    failed >= 0 &&
    blocks
      .slice(failed + 1)
      .every((b) => b.kind === "end" || b.kind === "update")
      ? blocks.findLast((b, i) => i < failed && b.kind === "user")?.id
      : undefined;
  // What the latest reply couldn't use the web for, unless it's been skipped.
  const asked = blocks.findLast((b) => b.kind === "user");
  const offline =
    useStore((s) => s.app?.prefs.webSearch && !s.skipped.includes(id)) &&
    !working &&
    asked
      ? blocks
          .slice(blocks.indexOf(asked))
          .findLast((b) => b.kind === "tool" && b.problem)?.problem
      : undefined;
  // What comes after a message being changed goes once it's sent.
  const going = editing ? blocks.findIndex((b) => b.id === editing) : -1;
  // A reply's model and time show while the pointer is on the reply: on
  // any of what Ollama did in that turn, or on them. ends maps each of
  // those to the end that closes its turn. Crossing the gap between them
  // doesn't hide them.
  const [hot, setHot] = useState("");
  const leave = useRef(0);
  // said is what Ollama wrote in each of those turns, to copy.
  const ends = new Map<string, string>();
  const said = new Map<string, string>();
  let closes = "";
  for (let i = blocks.length - 1; i >= 0; i--) {
    const { id, kind, text } = blocks[i];
    if (kind === "end") closes = id;
    if (kind === "user") closes = "";
    else if (closes) ends.set(id, closes);
    if (kind === "text" && closes && text?.trim()) {
      const after = said.get(closes);
      said.set(closes, text.trim() + (after ? "\n\n" + after : ""));
    }
  }
  const items = threadItems(blocks, thinking, working);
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
      className="@container flex flex-col gap-4"
      onMouseOver={point}
      onMouseLeave={() => {
        clearTimeout(leave.current);
        leave.current = window.setTimeout(() => setHot(""), 200);
      }}
    >
      {/* A message and its reply sit 28px apart, with room between for the
          message's buttons, and each turn starts 40px below the last. */}
      {items.map(({ at, steps }) => {
        const b = blocks[at];
        const time = b.kind === "user" && apart(blocks[at - 1]?.time, b.time);
        return (
          <Fragment key={b.id}>
            {time && <Separator>{when(b.time!)}</Separator>}
            <div
              data-block={b.id}
              className={`contents ${b.kind === "user" ? `[&>*]:mb-3 ${at > 0 && !time ? "[&>*]:mt-6" : ""}` : ""} ${going >= 0 && at > going ? "[&>*]:opacity-40" : ""} ${b.kind === "update" && at > 0 ? "[&>*]:mt-6" : ""} ${shown.current.ids.has(b.id) || b.kind === "user" ? "" : "[&>*]:animate-rise"}`}
            >
              <Guard instead={<Undrawn chat={id} block={b} />}>
                {steps ? (
                  <Steps steps={steps} />
                ) : b.kind === "user" ? (
                  editing === b.id ? (
                    <EditBox chat={id} block={b} />
                  ) : (
                    <Said block={b} chat={id} />
                  )
                ) : (
                  <BlockView
                    chat={id}
                    block={b}
                    said={said.get(b.id)}
                    live={working && b === last}
                    hot={hot === b.id}
                    retry={b === blocks[failed] ? retry : undefined}
                    mute={
                      b.kind === "end" &&
                      blocks.slice(0, at).findLast((o) => o.kind !== "thinking")
                        ?.kind === "user"
                    }
                  />
                )}
              </Guard>
            </div>
          </Fragment>
        );
      })}
      {offline && !retry && (
        <div className="mt-5">
          <ProblemCard problem={offline} retry={asked!.id} web />
        </div>
      )}
      {working && chat.downloading ? (
        <Fetching model={chat.model ?? ""} />
      ) : (
        working && !busy && <Typing note={chat.note} />
      )}
    </div>
  );
}

// apart says whether a message came long enough after what's before it for
// the time to show: an hour, or for a chat's first, before today.
function apart(before?: number, at?: number): boolean {
  if (!at) return false;
  if (before) return at - before > 3600_000;
  return new Date(at).toDateString() !== new Date().toDateString();
}

// Sent is a message the person sent: the images and files it came with,
// then what they wrote, on the right. One image shows as large as a
// bubble; several, as squares. While it's being changed, field is in the
// bubble's place.
export function Sent({
  text,
  files = [],
  at,
  field,
}: {
  text?: string;
  files?: Attached[];
  // at is the message's chat and block, once it's sent.
  at?: { id: string; block: string };
  field?: ReactNode;
}) {
  const images = files.filter((f) => f.thumb);
  const others = files.filter((f) => !f.thumb);
  return (
    <div className="flex flex-col items-end gap-1.5">
      {images.length > 0 && (
        <div className="flex max-w-[560px] flex-wrap justify-end gap-1.5">
          {images.map((f, i) => (
            <Picture
              key={i}
              file={f}
              from={at && { ...at, n: files.indexOf(f) }}
              className={`rounded-[18px] ${images.length === 1 ? "max-h-[260px] max-w-[300px]" : "size-[132px]"}`}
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
      {field ?? (text?.trim() && <UserBubble>{text}</UserBubble>)}
    </div>
  );
}

// useNear marks what it's on with data-near while it's in view, or within a
// screen of it.
let near: IntersectionObserver | undefined;
function useNear() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const root = el.closest("[data-scroller]");
    if (near?.root !== root)
      near = new IntersectionObserver(
        (seen) => {
          for (const { target, isIntersecting } of seen)
            target.toggleAttribute("data-near", isIntersecting);
        },
        { root, rootMargin: "100% 0px" },
      );
    near!.observe(el);
    return () => near!.unobserve(el);
  }, []);
  return ref;
}

// Said is a message in the transcript. Under it, while the pointer's there,
// are when it was, and buttons to change it and to copy it. They take no room,
// so nothing moves as they come and go.
const Said = memo(function Said({
  block: b,
  chat,
}: {
  block: Block;
  chat: string;
}) {
  const box = useNear();
  return (
    <div ref={box} className="dissolves group flex flex-col items-end">
      <div className="max-w-[calc(100%-56px)]">
        <Sent text={b.text} files={b.files} at={{ id: chat, block: b.id }} />
      </div>
      <div className="relative h-0 self-stretch">
        <div className="absolute top-0 right-0 flex items-center pt-0.5 text-[12px] whitespace-nowrap text-muted">
          <span
            data-aside
            className="flex items-center opacity-0 group-hover:opacity-100 has-[:focus-visible]:opacity-100 has-[[aria-expanded=true]]:opacity-100"
          >
            <span
              className="px-1.5"
              title={b.time ? new Date(b.time).toLocaleString() : undefined}
            >
              {ago(b.time)}
            </span>
            <button
              type="button"
              title="Edit message"
              aria-label="Edit message"
              onClick={() => startEditing(b.id)}
              className="grid size-6 place-items-center rounded-[6px] hover:bg-hover hover:text-ink"
            >
              <Icon name="pencil" size={11.5} />
            </button>
            <RequestButton block={b.id} />
            {b.text?.trim() && <CopyButton text={b.text} />}
          </span>
        </div>
      </div>
    </div>
  );
});

// EditBox is a message being changed: a text box the size of its bubble,
// where it was, that grows with what's typed. Sending it carries the chat on
// from there, without what came after. Return sends it. Escape leaves it as it
// was, and so does clicking away before anything's typed.
function EditBox({ chat, block: b }: { chat: string; block: Block }) {
  const was = b.text ?? "";
  const [text, setText] = useState(was);
  const [sending, setSending] = useState(false);
  const box = useRef<HTMLTextAreaElement>(null);
  const bubble = useSnug(text);
  const direction = messageDirection(text);
  useEffect(() => {
    const el = box.current!;
    const at = el.value.length;
    el.focus({ preventScroll: true });
    el.setSelectionRange(at, at);
    el.form!.scrollIntoView({ block: "nearest" });
  }, [chat, b.id]);
  const ready = !!text.trim() || !!b.files?.length;
  const save = async () => {
    if (!ready || sending) return;
    setSending(true);
    changed.top = box.current!.form!.getBoundingClientRect().top;
    changed.at = Date.now();
    if (!(await editMessage(b.id, text.trim()))) {
      changed.at = Infinity;
      setSending(false);
    }
  };
  const quiet =
    "rounded-[6px] px-1.5 py-0.5 font-medium hover:enabled:bg-hover hover:enabled:text-ink";
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        save();
      }}
      // The field keeps the cursor when what's around it is clicked.
      onMouseDown={(e) => e.target !== box.current && e.preventDefault()}
      className="flex scroll-mt-[calc(var(--bar)+16px)] scroll-mb-[140px] flex-col items-end"
    >
      <div className="max-w-[calc(100%-56px)]">
        <Sent
          files={b.files}
          at={{ id: chat, block: b.id }}
          field={
            <div
              ref={bubble}
              dir={direction}
              className="raised grid max-w-[560px] min-w-24 rounded-[20px] px-[15px] py-[7px] text-[15px] leading-6 [overflow-wrap:anywhere] whitespace-pre-wrap text-ink"
            >
              {/* The text, unseen, gives the bubble its size. */}
              <span aria-hidden className="invisible [grid-area:1/1]">
                {text + "\u200b"}
              </span>
              <textarea
                ref={box}
                dir={direction}
                rows={1}
                value={text}
                readOnly={sending}
                aria-label="Message"
                onChange={(e) => setText(e.target.value)}
                onBlur={() =>
                  document.hasFocus() && text === was && startEditing(null)
                }
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.preventDefault();
                    startEditing(null);
                  }
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    save();
                  }
                }}
                className="h-full w-[calc(100%+2px)] resize-none overflow-hidden bg-transparent [overflow-wrap:anywhere] whitespace-pre-wrap outline-0 [grid-area:1/1]"
              />
            </div>
          }
        />
      </div>
      <div className="relative h-0 self-stretch">
        <div className="absolute top-0 right-0 flex h-7 items-center pt-1 text-[12px] whitespace-nowrap text-muted">
          <button
            type="button"
            title="Cancel (Esc)"
            onClick={() => startEditing(null)}
            className={quiet}
          >
            Cancel
          </button>
          <button
            type="submit"
            title={`Send (${named("↩")})`}
            disabled={!ready || sending}
            className={`${quiet} text-text2`}
          >
            Send
          </button>
        </div>
      </div>
    </form>
  );
}

// UserBubble is the person's message, in a gray bubble on the right. A
// bubble's corners are half a line's height, so one of a line is a pill.
function UserBubble({ children }: { children: string }) {
  const bubble = useSnug(children);
  return (
    <div
      ref={bubble}
      dir={messageDirection(children)}
      // With "auto", each line goes its own way, as it does in a text box.
      className="max-w-[560px] [&[dir=auto]]:[unicode-bidi:plaintext] rounded-[20px] bg-bubble px-4 py-2 text-[15px] leading-6 [overflow-wrap:anywhere] whitespace-pre-wrap text-ink select-text"
    >
      {children}
    </div>
  );
}

// useSnug makes a bubble as wide as its words. CSS alone leaves one whose
// text wraps as wide as it can be, however short its lines are.
function useSnug(text: string) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current!;
    let room = 0;
    const fit = () => {
      if (!el.parentElement || room === el.parentElement.clientWidth) return;
      room = el.parentElement.clientWidth;
      el.style.width = "";
      if (el.offsetHeight < 50) return; // One line already is.
      const words = document.createRange();
      words.selectNodeContents(el.querySelector("[aria-hidden]") ?? el);
      // What's animating in is drawn smaller than it is.
      const drawn = el.getBoundingClientRect().width / el.offsetWidth || 1;
      const wide = words.getBoundingClientRect().width / drawn;
      // 32 is the space at its sides, and 1 is for rounding.
      el.style.width = `${Math.ceil(wide) + 33}px`;
    };
    fit();
    const watch = new ResizeObserver(fit);
    watch.observe(el.parentElement!);
    return () => watch.disconnect();
  }, [text]);
  return ref;
}

// Separator is when a message was sent, in the middle above it.
function Separator({ children }: { children: ReactNode }) {
  return (
    <div className="pt-5 pb-1 text-center text-[12px] text-muted">
      {children}
    </div>
  );
}

// Typing is three dots that say Ollama is at work: each swells and fades
// after the one before. They stay through the steps of a turn, so they don't
// blink between one call and the next. What takes a while, such as loading
// the model, is said beside them.
export function Typing({ note = "" }: { note?: string }) {
  return (
    <div
      aria-label="Ollama is working"
      className="-my-1 flex h-8 w-fit origin-left items-center gap-[5px] rounded-full bg-bubble px-3.5"
      style={{
        animation: "arrive 0.36s var(--ease-card) 0.12s backwards",
      }}
    >
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="size-[7px] animate-typing rounded-full bg-muted will-change-[opacity,transform]"
          style={{ animationDelay: `${i * 0.17}s` }}
        />
      ))}
      {/^(Loading|Trying)/.test(note) && (
        <span className="ml-1 text-[13px] text-muted">{note}</span>
      )}
    </div>
  );
}

// BlockView is drawn again only when what it's given changes, so a reply
// streaming in costs the same in a long chat as in a short one.
const BlockView = memo(function BlockView({
  chat,
  block: b,
  said,
  live,
  hot,
  retry,
  mute,
}: {
  chat: string;
  block: Block;
  said?: string;
  // live says the block is what the model is writing now, and hot that
  // the pointer is on the reply an end block closes.
  live?: boolean;
  hot?: boolean;
  // retry is the message to answer again, if it can be.
  retry?: string;
  // mute says the reply was stopped with nothing said.
  mute?: boolean;
}) {
  // What a reply changed shows in agent mode, which can show more of it.
  const changes = useStore(agentMode) ? b.changes : undefined;
  switch (b.kind) {
    case "text":
      return (live ? begun(b.text) : b.text?.trim()) ? (
        <div className="text-[15px] leading-6 [overflow-wrap:anywhere] text-ink">
          <Markdown text={b.text!} live={live} />
        </div>
      ) : null;
    case "error":
      if (!b.problem) return <Failed text={b.text ?? ""} retry={retry} />;
      // Once the chat has moved on, a line is enough.
      return retry ? (
        <ProblemCard problem={b.problem} retry={retry} />
      ) : (
        <div className="text-[15px] leading-6 text-muted">
          {b.problem.title}
        </div>
      );
    case "notice":
      return <Notice block={b} />;
    case "update":
      return <Updating model={b.model!} />;
    case "end":
      // What it changed is a line of its own. Copying the reply, and when it
      // was, take no room: they show in the gap under it, the time as long
      // ago as a person would say.
      return (
        <div className={changes || mute ? "" : "-mt-4"}>
          {mute && (
            <div className="text-[15px] leading-6 text-muted">Stopped</div>
          )}
          {changes && <ChangedLine block={b.id} files={changes} />}
          <div className="relative h-0">
            <div
              data-aside
              className={`absolute top-0.5 -left-1.5 flex items-center text-[12px] whitespace-nowrap text-muted has-[:focus-visible]:opacity-100 has-[[aria-expanded=true]]:opacity-100 ${hot ? "" : "opacity-0"}`}
            >
              {said && <CopyButton text={said} />}
              <RequestButton block={b.id} />
              <ReplyDetails block={b} />
              <span
                className="px-1.5"
                title={[
                  b.time && new Date(b.time).toLocaleString(),
                  b.model && modelName(b.model),
                ]
                  .filter(Boolean)
                  .join(", ")}
              >
                {ago(b.time)}
              </span>
            </div>
          </div>
        </div>
      );
    case "tool":
      return <Approval chat={chat} block={b} />;
  }
});

// RequestButton is, in developer mode, a button that shows the request a message
// began, or a reply came from, beside the chat, or puts it away.
function RequestButton({ block }: { block: string }) {
  const on = useStore((s) => s.app?.prefs.developer);
  const open = useStore((s) => s.panel === "request" && s.reply === block);
  if (!on) return null;
  return (
    <button
      type="button"
      title="API request"
      aria-label="API request"
      aria-expanded={open}
      onClick={() => (open ? showPanel(null) : showPanel("request", block))}
      className={`grid size-6 place-items-center rounded-[6px] hover:bg-hover hover:text-ink ${open ? "bg-hover text-ink" : ""}`}
    >
      <Icon name="curlybraces" size={11.5} />
    </button>
  );
}

// ReplyDetails is, in developer mode, a button that shows how a reply went, if
// that's known.
function ReplyDetails({ block: b }: { block: Block }) {
  const on = useStore((s) => s.app?.prefs.developer);
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const card = useRef<HTMLDivElement>(null);
  usePlace(card, () => button.current, "below start", open);
  const s = b.stats;
  if (!on || !s) return null;
  const n = (v: number) => v.toLocaleString();
  const time = (ms: number) =>
    ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
  const speed = (tokens?: number, ms?: number) =>
    tokens && ms ? `${n(Math.round((tokens * 1000) / ms))} tokens/s` : "";
  const rows = [
    ["Model", b.model],
    ["Requests", s.requests > 1 && n(s.requests)],
    ["Input", s.prompt && `${n(s.prompt)} tokens`],
    ["Cached", s.cached && `${n(s.cached)} tokens`],
    ["Output", s.reply && `${n(s.reply)} tokens`],
    [
      "Input speed",
      speed(Math.max(0, (s.prompt ?? 0) - (s.cached ?? 0)), s.promptTime),
    ],
    ["Output speed", speed(s.reply, s.replyTime)],
    ["Load time", s.load && time(s.load)],
    ["Total time", s.total && time(s.total)],
    ["Stop reason", s.reason],
  ].filter(([, v]) => v);
  return (
    <>
      <button
        ref={button}
        type="button"
        title="Reply details"
        aria-label="Reply details"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={`grid size-6 place-items-center rounded-[6px] hover:bg-hover hover:text-ink ${open ? "bg-hover text-ink" : ""}`}
      >
        <Icon name="info.circle" size={12.5} />
      </button>
      {open && (
        <Layer onClose={() => setOpen(false)}>
          <div
            ref={card}
            role="dialog"
            aria-label="Reply details"
            className={`${panel} animate-menu px-3.5 py-2.5`}
          >
            <dl className="m-0 grid grid-cols-[auto_auto] gap-x-6 gap-y-1 text-[13px]/5">
              {rows.map(([name, value]) => (
                <Fragment key={name as string}>
                  <dt className="text-muted">{name}</dt>
                  <dd className="m-0 text-right tabular-nums select-text">
                    {value}
                  </dd>
                </Fragment>
              ))}
            </dl>
          </div>
        </Layer>
      )}
    </>
  );
}

// ChangedLine is the files a reply changed, as a quiet line like the calls
// over it. It opens what changed in them beside the chat.
function ChangedLine({ block, files }: { block: string; files: Changed[] }) {
  const sum = (k: "added" | "removed") => files.reduce((n, f) => n + f[k], 0);
  const what =
    files.length === 1
      ? `${base(files[0].path)} ${{ new: "added", deleted: "deleted", "": "changed" }[files[0].state ?? ""]}`
      : filesChanged(files.length);
  return (
    <div className="-ml-1.5 flex min-w-0 items-center text-[15px] leading-6 text-muted">
      <button
        type="button"
        title={files.map((f) => f.path).join("\n")}
        onClick={() => showPanel("changes", block)}
        className="flex min-w-0 items-center gap-2 rounded-[8px] px-1.5 py-0.5 text-left hover:bg-hover hover:text-ink"
      >
        <Icon name="changes" size={13} />
        <span className="truncate">{what}</span>
        <Counts added={sum("added")} removed={sum("removed")} />
      </button>
    </div>
  );
}

// readable is a summary as headings and lists: the agent has the model write
// one as JSON.
function readable(text: string): string {
  try {
    const parts = JSON.parse(text.replace(/^```\w*\n|\n?```$/g, "")) as object;
    return Object.entries(parts)
      .filter(([, v]) => v?.length)
      .map(([k, v]) => {
        const name = k.charAt(0).toUpperCase() + k.slice(1).replace(/_/g, " ");
        const items = [v].flat().map((x: unknown) => {
          return "- " + (typeof x === "string" ? x : JSON.stringify(x));
        });
        return `**${name}**\n\n${items.join("\n")}`;
      })
      .join("\n\n");
  } catch {
    return text;
  }
}

// Notice is something Ollama did for the chat, such as make room in it.
// It opens to more on it.
function Notice({ block: b }: { block: Block }) {
  const [open, setOpen] = useState(false);
  const more = !!b.output?.trim();
  return (
    <div className="flex flex-col items-center gap-2 py-1">
      <button
        type="button"
        disabled={!more}
        aria-expanded={more ? open : undefined}
        onClick={() => setOpen(!open)}
        className="inline-flex items-center gap-1.5 text-[12.5px] text-muted hover:enabled:text-ink disabled:opacity-100"
      >
        <span className={b.state === "running" ? "shimmer" : ""}>{b.text}</span>
        {more && (
          <Icon
            name={open ? "chevron.down" : "chevron.right"}
            size={8}
            weight="semibold"
          />
        )}
      </button>
      {open && (
        <div className="max-h-[320px] w-full overflow-y-auto rounded-[12px] bg-hover px-4 py-3 text-[13.5px] leading-[1.5]">
          <Markdown text={readable(b.output!)} />
        </div>
      )}
    </div>
  );
}

// Updating is a model's newer version, as it downloads and once it's here. The
// one before it answers meanwhile.
function Updating({ model }: { model: string }) {
  const now = useStore((s) => s.pulls[model]);
  const name = modelName(model);
  if (now?.error)
    return (
      <div className="text-[15px] leading-6 text-muted">
        <div className="[overflow-wrap:anywhere]">
          {`Couldn't update ${name}: ${now.error}`}
        </div>
        <Pill onClick={() => pull(model)} className="mt-2.5">
          Try again
        </Pill>
      </div>
    );
  const going = now && !now.done;
  return (
    <div className="flex items-center gap-4 text-[15px] leading-6 text-muted">
      <span className="truncate">
        {going ? "Updating" : "Updated"} {name}
      </span>
      {going && (
        <>
          <Bar pull={now} />
          <span className="text-[13px] whitespace-nowrap tabular-nums @max-[400px]:hidden">
            {amount(now)}
          </span>
        </>
      )}
    </div>
  );
}

// Fetching is a chat's model as it downloads, before it answers.
function Fetching({ model }: { model: string }) {
  const last = useStore((s) => s.pulls[model]);
  const now = last && !last.done ? last : { model };
  return (
    <div
      aria-label="Ollama is working"
      className={`${askCard} origin-bottom-left animate-arrive p-5`}
    >
      <div className="mb-3.5 flex items-baseline gap-4">
        <span className="min-w-0 flex-1 truncate text-[16px] leading-[22px] font-semibold">
          Downloading {modelName(model)}
        </span>
        <span className="text-[13px] whitespace-nowrap text-muted tabular-nums">
          {amount(now)}
        </span>
      </div>
      <Bar pull={now} />
    </div>
  );
}

// Failed is a reply that went wrong, with what went wrong under it.
function Failed({ text, retry }: { text: string; retry?: string }) {
  return (
    <div className="flex gap-2.5">
      <span className="mt-[3px] text-muted">
        <Icon name="exclamationmark.triangle" size={14} />
      </span>
      <div className="min-w-0 flex-1">
        <div className="text-[15px] leading-6 text-text2">
          Something went wrong
        </div>
        <div className="mt-0.5 font-mono text-[12.5px] leading-[1.5] [overflow-wrap:anywhere] text-muted select-text">
          {text}
        </div>
        {retry && (
          <Pill onClick={() => again(retry)} className="mt-2.5">
            Try again
          </Pill>
        )}
      </div>
    </div>
  );
}

// toolOf is a call's tool. The one that runs commands is named for the shell,
// which on Windows is PowerShell.
const toolOf = (name = "") => {
  const tool = name.toLowerCase();
  return tool === "powershell" ? "bash" : tool;
};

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
    open_folder: [
      "Moving to|Moved to|move to",
      ` ${tilde(arg(b, "path"), get().app?.user.home)}`,
    ],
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
  const v = verbs[toolOf(b.name)];
  if (!v)
    return b.state === "running" ? (
      <span className="shimmer">{b.name}</span>
    ) : (
      b.name
    );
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
    case "stopped":
      return <>Stopped{what}</>;
  }
  return (
    <>
      <span className="shimmer">{doing}</span>
      {what}
    </>
  );
}

// askTitle says what a call that waits would do, with a file's whole path: its
// name alone doesn't say it's one of Git's own, say.
function askTitle(b: Block): string {
  const file = tilde(arg(b, "path"), get().app?.user.home);
  switch (toolOf(b.name)) {
    case "web_search":
      return "Search the web";
    case "web_fetch":
      return "Read " + site(b);
    case "bash":
      return "Run a command";
    case "read":
      return "Read " + file;
    case "write":
      return "Save " + file;
    case "edit":
      return b.args?.replace_all
        ? "Change every match in " + file
        : "Change " + file;
    case "open_folder":
      return "Work in another folder";
    case "skill":
      return "Use the skill " + arg(b, "name");
  }
  return "Use " + b.name;
}

// askDetail is all of what the call would do.
function askDetail(b: Block): string {
  const all = JSON.stringify(b.args ?? {}, null, 2);
  switch (toolOf(b.name)) {
    case "web_search":
      return arg(b, "query") || all;
    case "web_fetch":
      return arg(b, "url") || all;
    case "bash":
      return arg(b, "command") || all;
    case "read":
    case "open_folder":
      return arg(b, "path") || all;
    case "skill":
      return arg(b, "name") || all;
    case "write":
      return typeof b.args?.content === "string" ? b.args.content : all;
    case "edit": {
      const edits = b.args?.edits as Record<string, unknown>[];
      const right =
        Array.isArray(edits) &&
        edits.every(
          (e) =>
            typeof e?.old_text === "string" && typeof e.new_text === "string",
        );
      if (!right) return all;
      const lines = (s: unknown, mark: string) =>
        String(s)
          .split("\n")
          .map((l) => mark + l);
      return edits
        .map((e) =>
          [...lines(e.old_text, "- "), ...lines(e.new_text, "+ ")].join("\n"),
        )
        .join("\n\n");
    }
  }
  return all;
}

// shown is text with nothing in it out of sight: characters that take no room,
// or turn the text around them, are named, and a run of empty lines, which
// could push the rest away, is counted.
const unseen =
  /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}\u034f\u115f\u1160\u2800\u3164\uffa0]/gu;
const emoji = /\p{Extended_Pictographic}[\ufe0f\u{1f3fb}-\u{1f3ff}]?$/u;
const maxShown = 100_000;
export function shown(text: string): string {
  const rest = text.length - maxShown;
  const lines = text
    .slice(0, maxShown)
    .replace(/\r\n/g, "\n")
    .replace(unseen, (c: string, at: number, all: string) =>
      c === "\n" ||
      c === "\t" ||
      // It joins two emoji into one.
      (c === "\u200d" && emoji.test(all.slice(Math.max(0, at - 4), at)))
        ? c
        : `‹U+${c.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}›`,
    )
    .replace(
      /\n(?:[^\S\n]*\n){3,}/g,
      (run) => `\n‹${run.split("\n").length - 2} empty lines›\n`,
    );
  return rest > 0
    ? `${lines}\n‹${rest.toLocaleString()} more characters that aren't shown›`
    : lines;
}

function reviewText(r: Review): string {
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

// Approval asks the person about a call that waits: a command or a file
// change, and why auto review left it to them.
function Approval({ chat, block: b }: { chat: string; block: Block }) {
  // The keys answer the first call that waits. They're left out where there's
  // no room, and the buttons go one under another where there's less.
  const first = useStore((s) => waiting(s)?.id === b.id);
  const key = (k: string) =>
    first && (
      <span className="ml-1.5 font-normal opacity-50 @max-[540px]:hidden">
        {named(k)}
      </span>
    );
  useEffect(() => asks(b.id), [b.id]);
  return (
    <div data-approval={b.id} className={`${askCard} p-4`}>
      <div className="text-[15px] font-semibold [overflow-wrap:anywhere]">
        {shown(askTitle(b))}
      </div>
      {b.review?.rationale && (
        <div className="mt-0.5 text-[13.5px] text-muted">
          {b.review.rationale}
        </div>
      )}
      <Detail text={shown(askDetail(b))} />
      <div className="mt-4 flex justify-end gap-2 @max-[400px]:flex-col-reverse">
        <Pill
          className="mr-auto @max-[400px]:mr-0"
          onClick={() => approve(chat, b.id, false)}
        >
          Don't allow{key("Esc")}
        </Pill>
        {b.always && (
          <Pill onClick={() => approve(chat, b.id, true, true)}>
            {b.always}
            {key("⇧⌘↩")}
          </Pill>
        )}
        <Pill primary onClick={() => approve(chat, b.id, true)}>
          Allow{key("⌘↩")}
        </Pill>
      </div>
    </div>
  );
}

// Detail is all of what a call would do. When it doesn't fit, how much more
// there is shows over its end, until the person gets there.
function Detail({ text }: { text: string }) {
  const box = useRef<HTMLDivElement>(null);
  const [more, setMore] = useState(0);
  const look = () => {
    const { scrollHeight, clientHeight, scrollTop } = box.current!;
    const left = scrollHeight - clientHeight - scrollTop;
    setMore(left > 4 ? Math.ceil(left / 20) : 0);
  };
  useLayoutEffect(() => {
    look();
    const watch = new ResizeObserver(look);
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, [text]);
  return (
    <div className="relative mt-2.5">
      <div
        ref={box}
        onScroll={look}
        className="max-h-[260px] overflow-y-auto font-mono text-[12.5px] leading-5 [overflow-wrap:anywhere] whitespace-pre-wrap select-text"
      >
        {text}
      </div>
      {more > 0 && (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex h-14 items-end justify-center bg-linear-to-t from-page from-40% to-transparent">
          <button
            type="button"
            onClick={() =>
              box.current!.scrollTo({
                top: box.current!.scrollHeight,
                behavior: "smooth",
              })
            }
            className="pointer-events-auto text-[12.5px] font-medium text-ink underline underline-offset-4"
          >
            {more} more {more === 1 ? "line" : "lines"}
          </button>
        </div>
      )}
    </div>
  );
}

// Undrawn is a block that can't be drawn: its words, or for a call that waits,
// only a way to turn it down, as nobody can tell what it would do.
function Undrawn({ chat, block: b }: { chat: string; block: Block }) {
  if (b.state !== "waiting") {
    return (
      <div className="text-[15px] leading-6 [overflow-wrap:anywhere] whitespace-pre-wrap">
        {b.text ?? "This can't be shown."}
      </div>
    );
  }
  return (
    <div className={`${askCard} p-4`}>
      <div className="text-[15px] font-semibold">Can't show a preview</div>
      <Pill className="mt-4" onClick={() => approve(chat, b.id, false)}>
        Don't allow
      </Pill>
    </div>
  );
}

// pictures are the icons of problems that aren't with Ollama's cloud.
const pictures: Record<string, string> = {
  missing: "arrow.down.circle",
  images: "photo",
  server: "exclamationmark.triangle",
  offline: "wifi",
  memory: "exclamationmark.triangle",
  stopped: "exclamationmark.triangle",
  review: "lock.shield",
};

// Retention says Ollama Cloud keeps none of what it's sent, which Ollama
// calls zero data retention. The pointer on it says more at once.
function Retention() {
  return (
    <span className="group relative inline-flex shrink-0 items-center gap-1.5 rounded-full bg-green-bg px-2.5 py-[3px] text-[12.5px] font-medium text-green">
      <Icon name="lock.shield.fill" size={11.5} weight="semibold" />
      Zero data retention
      <span
        role="tooltip"
        className="float pointer-events-none absolute top-[calc(100%+8px)] left-0 z-10 w-[260px] rounded-[12px] p-3 text-[13px] leading-[1.45] font-normal text-ink opacity-0 transition-opacity group-hover:opacity-100"
      >
        Your messages and files are never stored or trained on.
      </span>
    </span>
  );
}

// ProblemCard is why a reply failed, or couldn't use the web, when it's
// something the person can fix, such as needing a plan. On the latest one,
// its buttons fix it, or go on without. Once they've been to ollama.com, trying
// again comes first.
function ProblemCard({
  problem,
  retry,
  web,
}: {
  problem: NonNullable<Block["problem"]>;
  // retry is the message to answer again.
  retry?: string;
  web?: boolean;
}) {
  const signedIn = useStore((s) => s.account?.signedIn);
  const cloudOff = useStore((s) => s.app?.cloudOff);
  const [o] = useKept("ollama");
  const model = useStore(selectedModel);
  const [went, setWent] = useState(false);
  // Back from signing in, the message goes.
  const signing = useRef(false);
  useEffect(() => {
    if (!signing.current || !signedIn) return;
    signing.current = false;
    if (retry && !other && !web) again(retry);
  }, [signedIn]);
  const { kind, title, link, url } = problem;
  const locked = kind === "cloud" && o?.cloudLocked;
  const detail = locked ? "Turned off by OLLAMA_NO_CLOUD." : problem.detail;
  const other = problem.model && problem.model !== model;
  const fixed =
    (kind === "signin" && signedIn) ||
    (kind === "cloud" && !cloudOff) ||
    (!web && !isCloud(model));

  type Button = { label: string; onClick(): void };
  const buttons: Button[] = [];
  // Auto review stopped a command: the card says why, and asks nothing.
  if (retry && kind !== "review") {
    if (!fixed) {
      if (kind === "signin")
        buttons.push({
          label: link || "Sign in",
          onClick: () => {
            signing.current = true;
            signIn();
          },
        });
      else if (kind === "cloud" && link && !locked)
        buttons.push({
          label: link,
          onClick: async () => {
            try {
              await setOllama({ cloud: true });
              up();
              again(retry);
            } catch (err) {
              toast(err);
            }
          },
        });
      else if (url && link)
        buttons.push({
          label: link,
          onClick: () => {
            openURL(url);
            setWent(true);
          },
        });
    }
    // The same model still can't see, or use the cloud.
    const stuck = (kind === "images" || locked) && !other;
    if (!stuck && (fixed || went || !buttons.length))
      buttons.unshift({
        label: "Try again",
        onClick: () => again(retry),
      });
    if (!fixed && web)
      buttons.push({ label: "Skip for now", onClick: skipWeb });
  }
  return (
    <div
      className={`${askCard} flex origin-bottom-left animate-arrive items-center gap-5 overflow-hidden p-5`}
    >
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[16px] leading-[22px] font-semibold">
          {title}
          {kind === "signin" && !web && <Retention />}
        </div>
        {detail && (
          <div className="mt-1 text-[14px] leading-[1.5] text-muted">
            {detail}
          </div>
        )}
        {buttons.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {buttons.map((b, i) => (
              <Pill key={b.label} primary={i === 0} onClick={b.onClick}>
                {b.label}
              </Pill>
            ))}
          </div>
        )}
      </div>
      {pictures[kind] && (
        <span className="mr-1 text-muted">
          <Icon name={pictures[kind]} size={30} />
        </span>
      )}
    </div>
  );
}

// Only developer mode shows a running timer.
function Thinking({ from }: { from?: number }) {
  const developer = useStore((s) => !!s.app?.prefs.developer);
  const now = useNow(developer);
  return (
    <>
      <span className="shimmer">Thinking</span>
      {developer && (
        <span className="ml-2 text-[13px] tabular-nums">
          {elapsed(from, now)}
        </span>
      )}
    </>
  );
}

function thought(ms?: number) {
  return ms ? `thought for ${duration(ms)}` : "thought";
}

function label({ block, live, ms }: Step) {
  if (block.kind === "tool") return action(block);
  if (live) return <Thinking from={block.time} />;
  return capital(thought(ms));
}

// quietWait is how long words stop before the dots show. A slow model's come
// more often than that. stepWait is how long after a call they wait.
const quietWait = 1500;
const stepWait = 250;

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

const stepButton =
  "inline-flex max-w-full items-center gap-1.5 text-[15px] leading-6 text-muted hover:enabled:text-ink disabled:opacity-100";

// A single step opens directly. Keep its detail open if more steps arrive.
const Steps = memo(function Steps({ steps }: { steps: Step[] }) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState<string[]>([]);
  const many = steps.length > 1;
  const row = (step: Step) => {
    const id = step.block.id;
    const show = expanded.includes(id);
    return (
      <Step
        key={id}
        step={step}
        inList={many}
        open={show}
        toggle={() => {
          if (!many) setOpen(!show);
          setExpanded(
            show ? expanded.filter((x) => x !== id) : [...expanded, id],
          );
        }}
      />
    );
  };
  if (!many) return row(steps[0]);

  const running = steps.filter((s) => s.live || s.block.state === "running");
  const now = running.findLast((s) => !s.block.away) ?? running.at(-1);
  return (
    <div className="flex min-w-0 flex-col items-start gap-2">
      <button
        type="button"
        data-row
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={stepButton}
      >
        <span className={`truncate ${chips}`}>
          {!now ? (
            stepSummary(steps)
          ) : open ? (
            plural(steps.length, "step")
          ) : (
            <>
              {label(now)}
              {running.length > 1 && ` and ${running.length - 1} more`}
            </>
          )}
        </span>
        <Icon
          name={open ? "chevron.down" : "chevron.right"}
          size={9}
          weight="semibold"
        />
      </button>
      {open ? (
        <div className="w-full divide-y divide-line overflow-hidden rounded-[13px] border border-line">
          {steps.map(row)}
        </div>
      ) : (
        now?.block.kind === "tool" && (
          <Live key={now.block.id} block={now.block} />
        )
      )}
    </div>
  );
}, sameSteps);

// Show the tail of a long-running call until its full output is open.
// A command can be stopped or sent to the background in either view.
function Live({
  block: b,
  expanded,
  inList,
}: {
  block: Block;
  expanded?: boolean;
  inList?: boolean;
}) {
  const chat = useStore((s) => s.open?.chat.id);
  const developer = useStore((s) => !!s.app?.prefs.developer);
  const [shown] = useState(Date.now);
  const start = b.time ?? shown;
  const out = !expanded && b.output?.trimEnd();
  const long = useAfter(start, b.output || b.away ? 700 : 3000, true);
  const now = useNow(developer);
  const controls = toolOf(b.name) === "bash" && !!chat;
  const status = [
    b.away && "In the background",
    developer && elapsed(start, now),
  ]
    .filter(Boolean)
    .join(" · ");
  if (!long || (!out && !controls && !status)) return null;
  const quiet =
    "rounded-[6px] px-1.5 py-0.5 text-text2 hover:bg-active hover:text-ink";
  return (
    <div
      className={`animate-fade ${expanded ? "-mt-1.5" : "rounded-[10px] bg-hover px-3 py-2"} ${inList ? "mx-3 mb-3" : "w-full"}`}
    >
      {out && (
        <pre className="m-0 overflow-hidden font-mono text-[12px] leading-[18px] text-text2">
          {out
            .split("\n")
            .slice(-6)
            .map((line, i) => (
              <div key={i} className="truncate">
                {line || " "}
              </div>
            ))}
        </pre>
      )}
      {(controls || status) && (
        <div
          className={`-mr-1.5 flex flex-wrap items-center gap-1 text-[12px] text-muted tabular-nums ${out ? "mt-1.5" : ""}`}
        >
          <span className="flex-1">{status}</span>
          {controls && !b.away && (
            <button
              type="button"
              title="Let the reply go on while it runs"
              onClick={() => commandTo(chat, b.id, "background")}
              className={quiet}
            >
              Run in background
            </button>
          )}
          {controls && (
            <button
              type="button"
              onClick={() => commandTo(chat, b.id, "stop")}
              className={quiet}
            >
              Stop
            </button>
          )}
        </div>
      )}
    </div>
  );
}

// A thought can finish without its block changing.
function sameSteps(a: { steps: Step[] }, b: { steps: Step[] }) {
  return (
    a.steps.length === b.steps.length &&
    a.steps.every(({ block, live, ms }, i) => {
      const next = b.steps[i];
      return block === next.block && live === next.live && ms === next.ms;
    })
  );
}

const chips =
  "[&_code]:rounded-[5px] [&_code]:bg-hover [&_code]:px-[5px] [&_code]:py-px [&_code]:font-mono [&_code]:text-[13.5px]";

// printed is what a call printed, if it printed something.
const printed = (b: Block) => {
  const out = b.output?.trim() ?? "";
  return out === "(no output)" ? "" : out;
};

// A row opens independently to the model's words or the call's output.
function Step({
  step,
  inList,
  open,
  toggle,
}: {
  step: Step;
  inList: boolean;
  open: boolean;
  toggle: () => void;
}) {
  const b = step.block;
  const more = b.kind === "thinking" || !!printed(b) || !!b.patch || !!b.review;
  const tone =
    b.state === "failed"
      ? "text-red"
      : b.state === "denied" || b.state === "skipped" || b.state === "stopped"
        ? "text-subtle"
        : "text-muted";
  return (
    <div
      className={inList ? "min-w-0" : "flex min-w-0 flex-col items-start gap-2"}
    >
      <button
        type="button"
        data-row
        title={toolOf(b.name) === "bash" ? arg(b, "command") : undefined}
        disabled={!more}
        aria-expanded={more ? open : undefined}
        onClick={toggle}
        className={
          inList
            ? `flex w-full items-center gap-1.5 px-3 py-1.5 text-left text-[14px] leading-6 ${tone} hover:enabled:text-ink disabled:opacity-100 focus-visible:-outline-offset-2`
            : stepButton
        }
      >
        <span className={`truncate ${chips}`}>
          {label(step)}
          {inList && query(b) && (
            <span className="text-subtle"> “{query(b)}”</span>
          )}
        </span>
        {more && (
          <Icon
            name={open ? "chevron.down" : "chevron.right"}
            size={inList ? 8 : 9}
            weight="semibold"
          />
        )}
      </button>
      {open && <StepDetail block={b} inList={inList} />}
      {b.state === "running" && (
        <Live block={b} expanded={open} inList={inList} />
      )}
    </div>
  );
}

// StepDetail shows the model's words, a call's output or a change to a file.
function StepDetail({ block: b, inList }: { block: Block; inList: boolean }) {
  if (b.kind === "thinking") {
    return (
      <div
        className={`max-h-[260px] overflow-y-auto text-[13.5px] leading-[1.55] [overflow-wrap:anywhere] whitespace-pre-wrap text-muted select-text ${inList ? "mx-3 mb-3" : "w-full border-l-2 border-line pl-3"}`}
      >
        {b.text?.trim() || "…"}
      </div>
    );
  }
  const output = printed(b);
  const pages = sources(b);
  const box =
    "m-0 max-h-[260px] w-full overflow-auto rounded-[10px] bg-hover px-3 py-2.5 font-mono text-[12px] leading-[1.55] whitespace-pre-wrap select-text";
  return (
    <div className={`flex w-full flex-col gap-2 ${inList ? "px-3 pb-3" : ""}`}>
      {b.review && (
        <div className="text-[12.5px] text-muted">{reviewText(b.review)}</div>
      )}
      {pages ? (
        <Sources pages={pages} query={inList ? "" : query(b)} />
      ) : b.patch ? (
        <div className="overflow-hidden rounded-[10px] border border-line">
          <Diff patch={b.patch} />
        </div>
      ) : (
        output && <Printed text={output} className={box} />
      )}
    </div>
  );
}

// heading is a line of a diff that says what changes, not a change.
const heading =
  /^(@@ |diff |index |--- |\+\+\+ |(new|deleted|old) (file )?mode |similarity |rename )/;

// Printed is what a call printed. A diff in it, as git diff prints one, has
// its added lines on green and its removed lines on red, edge to edge, so
// the box scrolls without a bar.
function Printed({ text, className }: { text: string; className: string }) {
  if (!/^@@ -\d+(,\d+)? \+\d+(,\d+)? @@/m.test(text)) {
    return <pre className={className}>{text}</pre>;
  }
  let hunk = false;
  return (
    <pre className={`${className} [&::-webkit-scrollbar]:w-0`}>
      {text.split("\n").map((line, i) => {
        if (line.startsWith("@@ ")) hunk = true;
        else if (line && !/^[ +\-\\]/.test(line)) hunk = false;
        const tone =
          hunk && line[0] === "+"
            ? "bg-green-bg"
            : hunk && line[0] === "-"
              ? "bg-red-bg"
              : heading.test(line)
                ? "text-muted"
                : "";
        return (
          <div key={i} className={`-mx-3 px-3 ${tone}`}>
            {line || " "}
          </div>
        );
      })}
    </pre>
  );
}

type Page = { title: string; url: string };

// query is what a web search looked for.
const query = (b: Block) =>
  toolOf(b.name) === "web_search" ? arg(b, "query") : "";

// sources are the pages a web call found or read, if it did. The agent's
// tools print them as text ("1. Title" then "URL: ..."); the Ollama app
// kept them as JSON, which may be cut short.
function sources(b: Block): Page[] | undefined {
  if (b.state !== "done" || !b.output) return;
  const out = b.output;
  const str = (s: string) => JSON.parse(s) as string;
  switch (toolOf(b.name)) {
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
      if (!arg(b, "url")) return;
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

// stepSummary says what the steps did, in the order each kind first came, with
// how many failed or were stopped, and then what didn't run: "Ran 4 commands
// (1 failed), read 2 files; 1 command didn't run". A kind that only failed is
// what it couldn't do, but a command that failed did run.
export function stepSummary(steps: Step[]): string {
  const blocks = steps.map((s) => s.block);
  const thoughts = steps.filter((s) => s.block.kind === "thinking");
  const ms = thoughts.every((s) => s.ms)
    ? thoughts.reduce((sum, s) => sum + s.ms!, 0)
    : undefined;
  const kept = (b: Block) => b.state === "denied" || b.state === "skipped";
  const ran = blocks.filter((b) => !kept(b));
  const failures = ran.filter((b) => b.state === "failed");
  const count = byKind(failures);
  const never = byKind(ran).filter(
    ([k, n]) => fails[k] && count.some(([f, m]) => f === k && m === n),
  );
  let text = byKind(ran)
    .map(([k, n]) =>
      k === "thinking"
        ? thought(ms)
        : (never.some(([f]) => f === k) ? fails : says)[k](n),
    )
    .join(", ");
  const failed = never.reduce((left, [, n]) => left - n, failures.length);
  const stopped = ran.filter((b) => b.state === "stopped").length;
  const notes = [stopped && `${stopped} stopped`, failed && `${failed} failed`];
  if (notes.some(Boolean)) text += ` (${notes.filter(Boolean).join(", ")})`;
  const not = byKind(blocks.filter(kept)).map(([k, n]) => stayed[k](n));
  if (not.length) text += (text ? "; " : "") + not.join(", ");
  return capital(text);
}

// byKind counts calls by kind, in the order the kinds first came.
function byKind(blocks: Block[]): [string, number][] {
  const count = new Map<string, number>();
  for (const b of blocks) {
    const k = b.kind === "thinking" ? "thinking" : kindOf(b.name);
    count.set(k, (count.get(k) ?? 0) + 1);
  }
  return [...count];
}

const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? "" : "s"}`;

const says: Record<string, (n: number) => string> = {
  command: (n) => `ran ${plural(n, "command")}`,
  read: (n) => `read ${plural(n, "file")}`,
  change: (n) => `changed ${plural(n, "file")}`,
  skill: (n) => `used ${plural(n, "skill")}`,
  folder: () => "moved to another folder",
  web: (n) => (n === 1 ? "searched the web" : `searched the web ${n} times`),
  page: (n) => `read ${plural(n, "web page")}`,
  other: (n) => `used ${plural(n, "tool")}`,
};

const some = (n: number, one: string) =>
  n === 1 ? "a " + one : plural(n, one);

const fails: Record<string, (n: number) => string> = {
  read: (n) => `couldn't read ${some(n, "file")}`,
  change: (n) => `couldn't change ${some(n, "file")}`,
  skill: (n) => `couldn't use ${some(n, "skill")}`,
  folder: () => "couldn't move to another folder",
  web: () => "couldn't search the web",
  page: (n) => `couldn't read ${some(n, "web page")}`,
  other: (n) => `couldn't use ${some(n, "tool")}`,
};

const were = (n: number) => (n === 1 ? "wasn't" : "weren't");

const stayed: Record<string, (n: number) => string> = {
  command: (n) => `${plural(n, "command")} didn't run`,
  read: (n) => `${plural(n, "file")} ${were(n)} read`,
  change: (n) => `${plural(n, "file")} ${were(n)} changed`,
  skill: (n) => `${plural(n, "skill")} ${were(n)} used`,
  folder: () => "the folder wasn't changed",
  web: (n) =>
    n === 1 ? "a web search didn't run" : `${n} web searches didn't run`,
  page: (n) => `${plural(n, "web page")} ${were(n)} opened`,
  other: (n) => `${plural(n, "tool")} ${were(n)} used`,
};

function kindOf(name = ""): string {
  switch (toolOf(name)) {
    case "bash":
      return "command";
    case "read":
      return "read";
    case "write":
    case "edit":
      return "change";
    case "skill":
      return "skill";
    case "open_folder":
      return "folder";
    case "web_search":
      return "web";
    case "web_fetch":
      return "page";
  }
  return "other";
}
