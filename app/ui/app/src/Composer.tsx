import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type Ref,
  type RefObject,
} from "react";
import { flushSync } from "react-dom";
import { call } from "./bridge";
import { Commands, listSkills, word, type Handle } from "./Commands";
import { ContextMenu, FolderButton, ModeMenu, ModelMenu } from "./Pickers";
import { Picture } from "./Picture";
import { Greeting, Hello, IncognitoNote } from "./Start";
import {
  agentMode,
  changeLast,
  discard,
  get,
  send,
  stop,
  takeDraft,
  toast,
  unqueue,
  update,
  useStore,
} from "./store";
import type { Attached, Outgoing, Queued } from "./types";
import { FileTile, Icon, isCloud, modelName } from "./ui";

// drafts are what's typed in each chat and not sent, while another's open. They
// go when the app quits, and an incognito chat's when it does.
type Draft = { text: string; files: Outgoing[] };
const drafts = new Map<string, Draft>();

// focusComposer puts the cursor in the message box.
export function focusComposer() {
  document.getElementById("composer")?.focus();
}

// Composer is the message box, a pill that floats over the chat's foot, with
// + to add photos and files, and Send, or Stop while the chat works. A message
// sent while it works doesn't stop it: the model gets to it at its next
// step. Under the box is the model, and in a chat, the folder it works
// in, how Ollama runs things, and how full the model's window is.
//
// What's added shows in the pill above the text; an image, PDF or text file
// pasted or dropped on the window is added too. Return sends what's typed,
// and what couldn't be sent comes back to the box. / and @ offer commands,
// skills and files over it (Commands). A pill above it points to a card that
// waits, while the card is out of sight below.
export function Composer({
  ref,
  scroller,
  centered,
  onSend,
}: {
  ref: Ref<HTMLFormElement>;
  scroller: RefObject<HTMLDivElement | null>;
  // centered puts the box in the middle of the chat until something's said.
  centered?: boolean;
  onSend(): void;
}) {
  const open = useStore((s) => s.open);
  const draft = useStore((s) => s.draft);
  const [text, setText] = useState("");
  const [files, setFiles] = useState<Outgoing[]>([]);
  const chat = open?.chat.id ?? "";
  const typing = useRef({ text, files, incognito: false });
  typing.current = { text, files, incognito: !!open?.chat.incognito };
  useLayoutEffect(() => {
    const was = drafts.get(chat);
    setText(was?.text ?? "");
    setFiles(was?.files ?? []);
    const { incognito } = typing.current;
    return () => {
      const { text, files } = typing.current;
      if (!incognito && (text || files.length))
        drafts.set(chat, { text, files });
      else drafts.delete(chat);
    };
  }, [chat]);
  const canAdd = useStore((s) => s.app?.host.files);
  const works = useStore(agentMode);
  const incognito = !!open?.chat.incognito;
  const box = useRef<HTMLTextAreaElement>(null);
  const commands = useRef<Handle>(null);
  const [cursor, setCursor] = useState(0);
  const busy =
    open?.chat.status === "working" || open?.chat.status === "waiting";
  const typed = text.trim() !== "" || files.length > 0;
  // Stop is Send's button while there's nothing to send.
  const stops = busy && !typed;
  const add = (more: Outgoing[]) => {
    setFiles((now) => [...now, ...more].slice(0, maxFiles));
    box.current?.focus();
  };
  const pick = async () => {
    try {
      add(await call<Attached[]>("files.pick"));
    } catch (err) {
      toast(err);
    }
  };

  // A file dropped anywhere on the window is added, rather than opened in
  // place of the page. While files are over the window, the chat says
  // they can be dropped (DropView). depth counts the elements they're over,
  // as each one they leave says so.
  const [over, setOver] = useState(false);
  useEffect(() => {
    let depth = 0;
    const files = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files");
    const enter = (e: DragEvent) => {
      if (!files(e)) return;
      depth++;
      setOver(true);
    };
    const leave = (e: DragEvent) => {
      if (files(e) && --depth <= 0) {
        depth = 0;
        setOver(false);
      }
    };
    const hover = (e: DragEvent) => {
      if (files(e)) e.preventDefault();
    };
    const drop = (e: DragEvent) => {
      depth = 0;
      setOver(false);
      if (!files(e)) return;
      e.preventDefault();
      dropped([...e.dataTransfer!.files]).then(add);
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", hover);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", hover);
      window.removeEventListener("drop", drop);
    };
  }, []);

  // A message that didn't go, or that was taken back, comes back to the box,
  // ahead of what's typed since.
  useEffect(() => {
    if (!draft) return;
    const { text, files = [] } = draft;
    const before = (now: string) =>
      [text, now].filter((t) => t.trim()).join("\n\n");
    if (draft.chat !== chat) {
      // It's for when that chat is open again.
      const was = drafts.get(draft.chat) ?? { text: "", files: [] };
      drafts.set(draft.chat, {
        text: before(was.text),
        files: [...files, ...was.files],
      });
    } else {
      setText(before);
      if (files.length) add(files);
      box.current?.focus();
    }
    takeDraft();
  }, [draft]);

  const { id, folder } = open?.chat ?? {};
  useEffect(() => {
    if (works && id) listSkills(id);
  }, [works, id, folder]);

  // The model starts loading as the person starts to type, so its reply
  // comes sooner.
  const begun = text !== "";
  useEffect(() => {
    if (begun) call("model.warm").catch(() => {});
  }, [begun]);

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }, [text]);

  // A chat opens with the cursor in the message box. Typing with nothing
  // else to type in types in the box, as in Messages: the box takes the
  // focus before the key lands, so the key, a paste or an input method's
  // text goes there. Not while a menu or anything over the window is open.
  useEffect(() => {
    box.current?.focus();
    const type = (e: KeyboardEvent) => {
      const paste = e.metaKey && !e.ctrlKey && !e.altKey && e.key === "v";
      const key =
        !e.metaKey && !e.ctrlKey && e.key.length === 1 && e.key !== " ";
      const t = e.target as HTMLElement;
      if (!(key || paste) || e.defaultPrevented) return;
      if (t.closest?.("input, textarea, select, [contenteditable]")) return;
      if (document.querySelector("[data-layer]")) return;
      const el = box.current;
      el?.focus();
      el?.setSelectionRange(el.value.length, el.value.length);
    };
    window.addEventListener("keydown", type);
    return () => window.removeEventListener("keydown", type);
  }, [open?.chat.id]);

  const submit = (what = text) => {
    if (!what.trim() && !files.length) return;
    const said = what.trim();
    if (commands.current?.ran(said)) return;
    const attached = files;
    setText("");
    setFiles([]);
    onSend();
    send(said, attached);
  };

  return (
    <>
      {over && <DropView high={centered} />}
      <form
        ref={ref}
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        data-beside
        className={`beside pointer-events-none absolute inset-x-0 z-[5] flex flex-col items-center pb-2 [--inset:24px] *:pointer-events-auto ${centered ? "bottom-[calc(50%-60px)]" : "bottom-0"}`}
      >
        <WaitingPill scroller={scroller} />
        {!!open?.queued?.length && (
          <Waiting chat={open.chat.id} queued={open.queued} />
        )}
        <div
          data-pill
          onMouseDown={(e) => {
            // The pill around the box puts the cursor in it.
            if ((e.target as HTMLElement).hasAttribute("data-fills")) {
              e.preventDefault();
              box.current?.focus();
            }
          }}
          data-fills
          className={`raised relative flex w-full max-w-[712px] cursor-text flex-col rounded-[28px] p-[10px] ${canAdd ? "" : "pl-5"}`}
        >
          {centered && incognito ? (
            <Hello>
              <Greeting incognito />
            </Hello>
          ) : centered ? (
            <Hello>
              <Newer or={<Greeting />} />
            </Hello>
          ) : (
            !busy && !incognito && <Newer />
          )}
          {(text.startsWith("/") || word(text, cursor)) && (
            <Commands
              ref={commands}
              text={text}
              cursor={cursor}
              onText={(now, at) => {
                flushSync(() => setText(now));
                box.current?.setSelectionRange(at, at);
                setCursor(at);
              }}
              onSend={submit}
            />
          )}
          {files.length > 0 && (
            <div data-fills className="flex flex-wrap gap-2 px-1 pt-1 pb-2.5">
              {files.map((f, i) => (
                <FileChip
                  key={`${i}:${f.path ?? f.name}`}
                  file={f}
                  onRemove={() => {
                    setFiles((now) => now.filter((_, j) => j !== i));
                    box.current?.focus();
                  }}
                />
              ))}
            </div>
          )}
          <div data-fills className="flex items-end gap-2">
            {canAdd && (
              <button
                type="button"
                title="Add photos and files"
                aria-label="Add photos and files"
                onClick={pick}
                className="grid size-[34px] shrink-0 place-items-center rounded-full text-muted transition-colors hover:bg-glass-hover hover:text-ink"
              >
                <Icon name="plus" size={17} weight="medium" />
              </button>
            )}
            <textarea
              ref={box}
              id="composer"
              dir="auto"
              rows={1}
              value={text}
              placeholder={
                busy
                  ? "Add a message"
                  : works && centered
                    ? "Message Ollama, or / for commands"
                    : "Message Ollama"
              }
              aria-label="Message"
              onChange={(e) => {
                setText(e.target.value);
                setCursor(e.target.selectionStart);
              }}
              onSelect={(e) => setCursor(e.currentTarget.selectionStart)}
              onPaste={(e) => {
                const files = [...e.clipboardData.files];
                if (!files.length) return;
                e.preventDefault();
                dropped(files).then(add);
              }}
              onKeyDown={(e) => {
                if (commands.current?.key(e)) return;
                if (e.key === "ArrowUp" && !typed) {
                  e.preventDefault();
                  changeLast();
                }
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.metaKey &&
                  !e.ctrlKey
                ) {
                  e.preventDefault();
                  if (typed) submit();
                }
              }}
              className="block max-h-[200px] min-w-0 flex-1 resize-none bg-transparent py-[5px] text-[16px] leading-6 text-ink outline-0 placeholder:text-subtle"
            />
            <button
              type="button"
              title={stops ? "Stop (Esc)" : "Send"}
              aria-label={stops ? "Stop" : "Send"}
              // The second click of two on Send isn't to stop the reply.
              onClick={(e) =>
                stops ? e.detail < 2 && stop(open!.chat.id) : submit()
              }
              className={`grid size-[34px] shrink-0 place-items-center rounded-full transition-colors ${stops ? "bg-glass-active text-ink" : typed ? "bg-ink text-page" : "text-subtle"}`}
            >
              {stops ? (
                <Icon name="stop.fill" size={12} weight="bold" />
              ) : (
                <Icon name="arrow.up" size={14} weight="bold" />
              )}
            </button>
          </div>
        </div>
        <div className="@container/row flex w-full max-w-[712px] items-center gap-0.5 px-2 pt-1.5">
          {works && <ModeMenu />}
          {works && <FolderButton />}
          <span className="flex-1" />
          <ModelMenu />
          <ContextMenu />
        </div>
        {centered && incognito && <IncognitoNote />}
      </form>
    </>
  );
}

// DropView outlines and tints the chat in blue while files are dragged over
// the window, and says to drop them: high up while the message box is in the
// middle. It starts where the sidebar ends (--edge).
function DropView({ high }: { high?: boolean }) {
  const incognito = useStore((s) => !!s.open?.chat.incognito);
  return (
    <div
      className={`pointer-events-none absolute inset-y-1.5 right-1.5 z-30 grid animate-fade justify-items-center rounded-[14px] border-2 border-accent bg-accent/9 ${high ? "items-start pt-[16vh]" : "items-center"} ${incognito ? "left-1.5" : "left-[calc(var(--edge,0px)+6px)]"}`}
    >
      <span className="rounded-full bg-(--system) px-3.5 py-1.5 text-[13px] font-medium text-white shadow-[0_4px_14px_rgba(0,0,0,0.12)]">
        Drop files here
      </span>
    </div>
  );
}

// A message comes with at most maxFiles files, as in Go.
const maxFiles = 10;

// maxData is how big a file pasted or dropped can be, as in Go.
const maxData = 20 << 20;

// readable says a file pasted or dropped is one Ollama can read without its
// path: an image, a PDF, a Word document or text. What kind it's said to be
// isn't enough: code is often of none. Text has no zeros, unless it starts by
// saying it's UTF-16.
async function readable(f: File): Promise<boolean> {
  if (/^image\/|^application\/pdf$/.test(f.type)) return true;
  if (/\.do[ct][xm]$/i.test(f.name)) return true;
  const bytes = new Uint8Array(await f.arrayBuffer().catch(() => []));
  const wide = /^(255,254|254,255)$/.test(String(bytes.slice(0, 2)));
  return bytes.length > 0 && (wide || !bytes.includes(0));
}

// dropped reads the files pasted or dropped that can be, to send as data.
// Others have no path here, so for agent mode to work on them, they're added
// with +.
async function dropped(list: File[]): Promise<Outgoing[]> {
  const small = list.filter((f) => f.size <= maxData);
  const can = await Promise.all(small.map(readable));
  const files = small.filter((_, i) => can[i]);
  const not = small.find((_, i) => !can[i]);
  if (small.length < list.length) toast("Files can be up to 20 MB");
  else if (not)
    toast(
      agentMode(get())
        ? `Use + to add ${not.name}`
        : `${not.name} isn't a photo, PDF, Word or text file`,
    );
  return Promise.all(
    files.map(
      (f) =>
        new Promise<Outgoing>((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => {
            const url = String(r.result);
            resolve({
              name: f.name || "Image",
              thumb: f.type.startsWith("image/") ? url : undefined,
              data: url.slice(url.indexOf(",") + 1),
            });
          };
          r.onerror = () => reject(r.error);
          r.readAsDataURL(f);
        }),
    ),
  );
}

// FileChip is a file added to a message before it's sent: an image as a
// small square of it, another file as a card with its name and kind, and
// on the pointer, a button that takes it out.
function FileChip({ file, onRemove }: { file: Outgoing; onRemove(): void }) {
  return (
    <div className="group relative">
      {file.thumb ? (
        <Picture file={file} className="size-14 rounded-[12px]" />
      ) : (
        <FileTile file={file} />
      )}
      <button
        type="button"
        title={`Remove ${file.name}`}
        aria-label={`Remove ${file.name}`}
        onClick={onRemove}
        className="absolute -top-1.5 -right-1.5 grid size-5 place-items-center rounded-full border-2 border-raised bg-ink text-page opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100"
      >
        <Icon name="xmark" size={8} weight="bold" />
      </button>
    </div>
  );
}

// looked is when ollama.com was last asked of each model, and whether it has a
// newer version. It's asked again after an hour. A notice closed, or a model
// updated, is as if it hadn't, until the app starts again.
const looked = new Map<string, { at: number; newer: Promise<boolean> }>();

// Newer floats over the message box while ollama.com has a newer version of the
// model in use, as the Ollama app always said, and downloads it in the chat.
// It waits for a reply to finish. In a new chat it's said in place of the
// greeting, or.
function Newer({ or }: { or?: ReactNode }) {
  const model = useStore((s) => s.app?.prefs.model ?? "");
  const [newer, setNewer] = useState(false);

  useEffect(() => {
    setNewer(false);
    if (!model || isCloud(model)) return;
    let last = looked.get(model);
    if (!last || Date.now() - last.at > 3_600_000) {
      const answer = call<{ newer: boolean }>("model.newer", { model });
      last = { at: Date.now(), newer: answer.then(({ newer }) => newer) };
      looked.set(model, last);
    }
    let live = true;
    last.newer.then(
      (newer) => live && setNewer(newer),
      () => looked.delete(model),
    );
    return () => {
      live = false;
    };
  }, [model]);

  if (!newer) return or;
  const close = () => {
    looked.set(model, { at: Infinity, newer: Promise.resolve(false) });
    setNewer(false);
    focusComposer();
  };
  return (
    <div
      className={`flex items-center gap-2 whitespace-nowrap ${or ? "h-7 justify-center text-[15px] text-ink" : "absolute bottom-[calc(100%+8px)] left-1/2 max-w-full -translate-x-1/2 animate-rise cursor-default float rounded-full py-1 pr-1.5 pl-3 text-[12.5px] text-text2"}`}
    >
      <span className="truncate">A newer {modelName(model)} is available</span>
      <button
        type="button"
        onClick={() => {
          close();
          update(model);
        }}
        className="rounded-full px-2 py-0.5 font-medium text-ink hover:bg-hover"
      >
        Update
      </button>
      <button
        type="button"
        title="Close"
        aria-label="Close"
        onClick={close}
        className="grid size-5 place-items-center rounded-full text-muted hover:bg-hover hover:text-ink"
      >
        <Icon name="xmark" size={9} weight="semibold" />
      </button>
    </div>
  );
}

// Waiting are messages sent while Ollama works, which it gets to at its next
// step, in a strip on top of the message box. Until then they can go back to
// the box to be changed, or be removed.
function Waiting({ chat, queued }: { chat: string; queued: Queued[] }) {
  const button =
    "grid size-7 shrink-0 place-items-center rounded-[8px] text-muted hover:bg-hover hover:text-ink";
  return (
    <div
      aria-label="Waiting to send"
      className="-mb-3 flex max-h-[122px] w-[calc(100%-40px)] max-w-[672px] cursor-default flex-col overflow-y-auto rounded-t-[16px] border border-b-0 border-line2 bg-page pt-1 pr-1.5 pb-4 pl-3.5"
    >
      {queued.map((q) => (
        <div
          key={q.id}
          className="flex h-8 shrink-0 animate-rise items-center gap-2.5 text-[14px] text-text2"
        >
          <span className="text-subtle">
            <Icon name="clock" size={13} />
          </span>
          <span className="min-w-0 flex-1 truncate">
            {q.text?.trim() || q.files?.map((f) => f.name).join(", ")}
          </span>
          <button
            type="button"
            title="Edit"
            aria-label="Edit"
            onClick={() => unqueue(chat, q.id)}
            className={button}
          >
            <Icon name="pencil" size={12.5} />
          </button>
          <button
            type="button"
            title="Remove"
            aria-label="Remove"
            onClick={() => discard(chat, q.id)}
            className={`${button} -ml-2.5`}
          >
            <Icon name="xmark" size={11} />
          </button>
        </div>
      ))}
    </div>
  );
}

// WaitingPill floats over the chat, above the message box, so showing it
// changes nothing it's measured from. It shows while every card that waits
// is out of sight under the box, and a click brings the first into view.
function WaitingPill({
  scroller,
}: {
  scroller: RefObject<HTMLDivElement | null>;
}) {
  const open = useStore((s) => s.open);
  const pill = useRef<HTMLButtonElement>(null);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const look = () => {
      const cards = el.querySelectorAll("[data-approval]");
      const box =
        pill.current?.nextElementSibling?.getBoundingClientRect().top ?? 0;
      setShown(
        cards.length > 0 &&
          ![...cards].some((c) => c.getBoundingClientRect().top < box),
      );
    };
    look();
    el.addEventListener("scroll", look);
    return () => el.removeEventListener("scroll", look);
  }, [scroller, open]);

  return (
    <button
      ref={pill}
      type="button"
      hidden={!shown}
      onClick={() =>
        scroller.current
          ?.querySelector("[data-approval]")
          ?.scrollIntoView({ behavior: "smooth", block: "center" })
      }
      className="float absolute bottom-[calc(100%+8px)] inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[12.5px] text-text2 hover:text-ink"
    >
      Waiting for your answer
      <Icon name="arrow.down" size={10} weight="semibold" />
    </button>
  );
}
