import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { windows } from "./bridge";
import { dropAsk, pull, sendAsked, sendHere, useKept, useStore } from "./store";
import { Sent } from "./Blocks";
import { Icon, Spinner, askCard, byPower, modelName } from "./ui";

// Answer is one of a question's answers: what it does, and a word on it.
export type Answer = { label: string; note?: string; onPick(): void };

// Ask is a question Ollama asks in the chat, as Claude asks one: a card
// with what it's about, then numbered answers, the first the one to pick.
// The arrow keys move between them, Return or an answer's number picks
// one, and Escape closes the card when it can be closed. A card that asks
// as it arrives takes the keys at once.
export function Ask({
  icon,
  title,
  detail,
  badge,
  answers,
  waiting,
  focus,
  onClose,
  children,
}: {
  icon: string;
  title: string;
  detail?: string;
  // badge goes at the end of the title's line.
  badge?: ReactNode;
  answers: Answer[];
  // waiting says what the card waits on, such as signing in.
  waiting?: string;
  focus?: boolean;
  onClose?: () => void;
  // children go between what it's about and the answers.
  children?: ReactNode;
}) {
  const card = useRef<HTMLDivElement>(null);
  const [chosen, setAt] = useState(0);
  const at = Math.min(chosen, answers.length - 1);

  useEffect(() => {
    if (focus) card.current?.focus({ preventScroll: true });
  }, [focus]);

  const keys = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const n = Number(e.key);
    let pick = -1;
    if (n >= 1 && n <= answers.length) pick = n - 1;
    else if (e.key === "Enter") pick = at;
    else if (e.key === "ArrowDown") setAt((at + 1) % answers.length);
    else if (e.key === "ArrowUp")
      setAt((at + answers.length - 1) % answers.length);
    else if (e.key === "Escape" && onClose) onClose();
    else return;
    e.preventDefault();
    if (pick >= 0) answers[pick].onPick();
  };

  return (
    <div
      ref={card}
      tabIndex={-1}
      onKeyDown={keys}
      className={`${askCard} origin-bottom-left animate-arrive p-2.5 outline-none`}
    >
      <div className="flex items-start gap-3 px-2.5 pt-2">
        <span className="mt-[3px] text-text2">
          <Icon name={icon} size={16} />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <div className="text-[16px] leading-[22px] font-semibold">
              {title}
            </div>
            {badge}
          </div>
          {detail && (
            <div className="mt-1.5 text-[14px] leading-[1.5] text-muted">
              {detail}
            </div>
          )}
        </div>
        {onClose && (
          <button
            type="button"
            title="Close"
            aria-label="Close"
            onClick={onClose}
            className="-mt-0.5 -mr-1 grid size-7 shrink-0 place-items-center rounded-lg text-subtle hover:bg-hover hover:text-ink"
          >
            <Icon name="xmark" size={10.5} weight="semibold" />
          </button>
        )}
      </div>
      {children && <div className="mt-4 px-2.5">{children}</div>}
      {answers.length > 0 && (
        <div className="mt-4 flex flex-col gap-1">
          {answers.map((a, i) => (
            <button
              key={a.label}
              type="button"
              onClick={a.onPick}
              onMouseEnter={() => setAt(i)}
              className={`flex w-full items-start gap-3.5 rounded-[12px] px-2.5 py-2.5 text-left transition-colors ${i === at ? "bg-active" : ""}`}
            >
              <span
                className={`grid size-6 shrink-0 place-items-center rounded-[7px] border text-[12.5px] font-medium ${i === at ? "border-transparent bg-ink text-page" : "border-line bg-page text-muted"}`}
              >
                {i + 1}
              </span>
              <span className="flex min-w-0 flex-col gap-0.5 pt-px">
                <span className="text-[15px] leading-[22px] font-medium">
                  {a.label}
                </span>
                {a.note && (
                  <span className="text-[13.5px] leading-[1.4] text-muted">
                    {a.note}
                  </span>
                )}
              </span>
            </button>
          ))}
        </div>
      )}
      {waiting && (
        <div className="flex items-center gap-2 px-2.5 pt-2 pb-1 text-[13.5px] text-muted">
          <Spinner small /> {waiting}
        </div>
      )}
      {answers.length === 0 && !waiting && <div className="h-1" />}
    </div>
  );
}

// Retention says Ollama Cloud keeps none of what it's sent, which Ollama
// calls zero data retention. The pointer on it says more at once.
export function Retention() {
  return (
    <span className="group relative inline-flex shrink-0 items-center gap-1.5 rounded-full bg-green-bg px-2.5 py-[3px] text-[12.5px] font-medium text-green">
      <Icon name="lock.shield.fill" size={11.5} weight="semibold" />
      Zero data retention
      <span
        role="tooltip"
        className="pointer-events-none absolute top-[calc(100%+8px)] left-0 z-10 w-[260px] rounded-[12px] bg-page p-3 text-[13px] leading-[1.45] font-normal text-ink opacity-0 shadow-[0_10px_30px_rgba(0,0,0,0.13),0_2px_6px_rgba(0,0,0,0.06)] ring-1 ring-black/[0.04] transition-opacity group-hover:opacity-100"
      >
        Ollama never keeps or trains on your messages or the files sent with
        them.
      </span>
    </span>
  );
}

const computer = windows ? "PC" : "Mac";

// CloudAsk holds a message for a model in Ollama Cloud in its chat, where
// a sent message goes, and asks under it before it leaves the computer:
// send it this once, always, or to a model here instead. Signed out, it
// signs in first and sends once the person's back. Closing it puts the
// message back in the box.
export function CloudAsk() {
  const ask = useStore((s) => s.ask);
  const chat = useStore((s) => s.open?.chat.id);
  const signedIn = useStore((s) => s.account?.signedIn);
  const [models] = useKept("models");
  if (!ask || ask.chat !== chat || ask.download) return null;

  const name = modelName(ask.model);
  const here = byPower(models?.models ?? []).find(
    (m) => !m.cloud && m.installed,
  );
  const answers: Answer[] = signedIn
    ? [
        { label: "Send to Ollama Cloud", onPick: () => sendAsked() },
        {
          label: "Always send to Ollama Cloud",
          note: "Don't ask again. You can change this in Settings.",
          onPick: () => sendAsked(true),
        },
      ]
    : [
        {
          label: "Sign in to send",
          note: "An Ollama account is free. Your message goes once you're back.",
          onPick: () => sendAsked(),
        },
      ];
  if (here) {
    answers.push({
      label: `Send to ${modelName(here.name)} instead`,
      note: `Runs on your ${computer}`,
      onPick: () => sendHere(here.name),
    });
  }
  return (
    <>
      <div
        key={ask.text}
        className="contents [&>*]:origin-bottom-right [&>*]:animate-arrive"
      >
        <Sent text={ask.text} files={ask.files} />
      </div>
      {!ask.sending && (
        <Ask
          key={ask.text}
          focus
          icon="cloud"
          title="Send to Ollama Cloud?"
          badge={<Retention />}
          detail={`${name} runs in Ollama Cloud, not on your ${computer}. It sees your message, and the files it reads to answer.`}
          answers={answers}
          waiting={
            ask.waiting ? "Finish signing in in your browser" : undefined
          }
          onClose={dropAsk}
        />
      )}
    </>
  );
}

// DownloadAsk holds a message in its chat while its model downloads,
// and it goes by itself once it has. A download that isn't going, such as
// one that failed, starts from here, or the message goes to a model that's
// here already. Closing it puts the message back in the box, and leaves the
// download going.
export function DownloadAsk() {
  const ask = useStore((s) => s.ask);
  const chat = useStore((s) => s.open?.chat.id);
  const pulls = useStore((s) => s.pulls);
  const [models] = useKept("models");
  if (!ask?.download || ask.chat !== chat) return null;

  const name = modelName(ask.model);
  const now = pulls[ask.model];
  const going = !!now && !now.done;
  const size = models?.models.find((m) => m.name === ask.model)?.size;
  const gb = (n: number) => (n / 1e9).toFixed(1);
  const here = byPower(models?.models ?? []).find(
    (m) => !m.cloud && m.installed,
  );
  const answers: Answer[] = [];
  if (!going) {
    answers.push({
      label: now?.error ? "Try again" : "Download",
      note: size ? `${gb(size)} GB` : undefined,
      onPick: () => pull(ask.model),
    });
  }
  if (here) {
    answers.push({
      label: `Send to ${modelName(here.name)} instead`,
      note: "It's here already",
      onPick: () => sendHere(here.name),
    });
  }
  return (
    <>
      <Sent text={ask.text} files={ask.files} />
      {!ask.sending && (
        <Ask
          key={ask.text}
          focus
          icon="arrow.down.circle"
          title={going ? `Downloading ${name}` : `${name} isn't downloaded yet`}
          detail={
            now?.error
              ? `The download stopped: ${now.error}`
              : `Your message goes once it's here. Then it runs on your ${computer}, offline too.`
          }
          answers={answers}
          onClose={dropAsk}
        >
          {going && (
            <div className="flex items-center gap-3 text-[13px] text-muted tabular-nums">
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-active">
                <div
                  className="h-full rounded-full bg-ink transition-[width] duration-300"
                  style={{
                    width: `${now.total ? (100 * (now.completed ?? 0)) / now.total : 0}%`,
                  }}
                />
              </div>
              {now.total
                ? `${gb(now.completed ?? 0)} of ${gb(now.total)} GB`
                : "Starting\u2026"}
            </div>
          )}
        </Ask>
      )}
    </>
  );
}
