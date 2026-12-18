import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type Ref,
  type RefObject,
} from "react";
import { call } from "./bridge";
import { ContextMenu, FolderButton, ModeMenu, ModelMenu } from "./Pickers";
import {
  blank,
  changeLast,
  send,
  stop,
  takeDraft,
  toast,
  useStore,
} from "./store";
import type { Attached, Outgoing } from "./types";
import { FileTile, Icon } from "./ui";

// focusComposer puts the cursor in the message box.
export function focusComposer() {
  document.getElementById("composer")?.focus();
}

// Composer is the message box, a pill that floats over the chat's foot, with
// + to add photos and files, Stop while the chat works, and Send. A message
// sent while it works doesn't stop it: the model gets to it at its next
// step. Under the box is the model, and in a chat, the folder it works
// in, how Ollama runs things, and how full the model's window is.
//
// What's added shows in the pill above the text; an image, PDF or text file
// pasted or dropped on the window is added too. Return sends what's typed,
// and what couldn't be sent comes back to the box. A pill above it points to
// a card that waits, while the card is out of sight below.
export function Composer({
  ref,
  scroller,
  centered,
  intro,
  outro,
  onSend,
}: {
  ref: Ref<HTMLFormElement>;
  scroller: RefObject<HTMLDivElement | null>;
  // centered puts the box in the middle of the chat, with intro above it
  // and outro under it, until something's said.
  centered?: boolean;
  intro?: ReactNode;
  outro?: ReactNode;
  onSend(): void;
}) {
  const open = useStore((s) => s.open);
  const draft = useStore((s) => s.draft);
  const [text, setText] = useState("");
  const [files, setFiles] = useState<Outgoing[]>([]);
  const canAdd = useStore((s) => s.app?.host.files);
  const box = useRef<HTMLTextAreaElement>(null);
  const busy =
    open?.chat.status === "working" || open?.chat.status === "waiting";
  const typed = text.trim() !== "" || files.length > 0;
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
  // place of the page.
  useEffect(() => {
    const over = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes("Files")) e.preventDefault();
    };
    const drop = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      dropped([...e.dataTransfer.files]).then(add);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, []);

  // A message that didn't go, or that was taken back, comes back to the box,
  // ahead of what's typed since.
  useEffect(() => {
    if (!draft) return;
    setText((now) =>
      blank() || !now.trim() ? draft.text : `${draft.text}\n\n${now}`,
    );
    if (draft.files?.length) add(draft.files);
    takeDraft();
    box.current?.focus();
  }, [draft]);

  // The model starts loading as the person starts to type, so its reply
  // comes sooner.
  const typing = text !== "";
  useEffect(() => {
    if (typing) call("model.warm").catch(() => {});
  }, [typing]);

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

  const submit = async () => {
    if (!typed) return;
    const said = text.trim();
    const attached = files;
    setText("");
    setFiles([]);
    onSend();
    if (!(await send(said, undefined, attached))) {
      setText((now) => now || said);
      setFiles((now) => (now.length ? now : attached));
    }
  };

  return (
    <form
      ref={ref}
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
      data-beside
      className={`beside pointer-events-none absolute inset-x-0 z-[5] flex flex-col items-center pb-2 [--inset:24px] transition-[bottom] duration-300 ease-card *:pointer-events-auto ${centered ? "bottom-[calc(50%-120px)]" : "bottom-0"}`}
    >
      {intro}
      <WaitingPill scroller={scroller} />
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
        className={`flex w-full max-w-[712px] cursor-text flex-col rounded-[28px] border border-line bg-page p-[10px] shadow-[0_4px_16px_rgba(0,0,0,0.07),0_1px_3px_rgba(0,0,0,0.05)] ${canAdd ? "" : "pl-5"}`}
      >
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
              className="grid size-[34px] shrink-0 place-items-center rounded-full text-muted transition-colors hover:bg-hover hover:text-ink"
            >
              <Icon name="plus" size={17} weight="medium" />
            </button>
          )}
          <textarea
            ref={box}
            id="composer"
            rows={1}
            value={text}
            placeholder={busy ? "Add a message" : "Message Ollama"}
            aria-label="Message"
            onChange={(e) => setText(e.target.value)}
            onPaste={(e) => {
              const files = [...e.clipboardData.files];
              if (!files.length) return;
              e.preventDefault();
              dropped(files).then(add);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowUp" && !typed) {
                e.preventDefault();
                changeLast();
              }
              if (
                e.key === "Enter" &&
                !e.shiftKey &&
                !e.metaKey &&
                !e.ctrlKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                if (typed) submit();
              }
            }}
            className="block max-h-[200px] min-w-0 flex-1 resize-none bg-transparent py-[5px] text-[15px] leading-6 text-ink outline-0 placeholder:text-subtle"
          />
          {busy && open && (
            <button
              type="button"
              title="Stop (Esc)"
              aria-label="Stop"
              onClick={() => stop(open.chat.id)}
              className="grid size-[34px] shrink-0 place-items-center rounded-full bg-active text-ink"
            >
              <Icon name="stop.fill" size={12} weight="bold" />
            </button>
          )}
          <button
            type="submit"
            title="Send"
            aria-label="Send"
            className={`grid size-[34px] shrink-0 place-items-center rounded-full transition-colors ${typed ? "bg-ink text-page" : "text-subtle"}`}
          >
            <Icon name="arrow.up" size={14} weight="bold" />
          </button>
        </div>
      </div>
      <div className="flex w-full max-w-[712px] items-center gap-0.5 px-2 pt-1.5">
        <FolderButton />
        <span className="flex-1" />
        <ModelMenu />
        <ModeMenu />
        <ContextMenu />
      </div>
      {outro}
    </form>
  );
}

// A message comes with at most maxFiles files, as in Go.
const maxFiles = 10;

// maxData is how big a file pasted or dropped can be, as in Go.
const maxData = 20 << 20;

// readable says a file pasted or dropped is one Ollama can read without its
// path: an image, a PDF or text.
const readable = (f: File) =>
  /^(image\/|text\/)/.test(f.type) ||
  ["application/pdf", "application/json"].includes(f.type);

// dropped reads the images, PDFs and text files pasted or dropped, to send
// as data. Other files have no path here, so they're added with +.
async function dropped(list: File[]): Promise<Outgoing[]> {
  const files = list.filter((f) => readable(f) && f.size <= maxData);
  if (files.length < list.length)
    toast(
      list.some((f) => f.size > maxData)
        ? "Files can be up to 20 MB."
        : "Add files other than images, PDFs and text with +.",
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
      <FileTile file={file} />
      <button
        type="button"
        title={`Remove ${file.name}`}
        aria-label={`Remove ${file.name}`}
        onClick={onRemove}
        className="absolute -top-1.5 -right-1.5 grid size-5 place-items-center rounded-full border-2 border-page bg-ink text-page opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100"
      >
        <Icon name="xmark" size={8} weight="bold" />
      </button>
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
      className="absolute bottom-[calc(100%+8px)] left-1/2 inline-flex -translate-x-1/2 items-center gap-1.5 rounded-full bg-page px-3 py-1.5 text-[12.5px] text-text2 shadow-[0_2px_10px_rgba(0,0,0,0.1),0_0_0_0.5px_rgba(0,0,0,0.08)] hover:text-ink active:-translate-x-1/2"
    >
      Waiting for your answer
      <Icon name="arrow.down" size={10} weight="semibold" />
    </button>
  );
}
