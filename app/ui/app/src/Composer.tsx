import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type Ref,
  type RefObject,
} from "react";
import { call } from "./bridge";
import { Label, Layer, Panel, Row, Rule } from "./Menu";
import {
  pickModel,
  refresh,
  send,
  setPrefs,
  stop,
  takeDraft,
  toast,
  useKept,
  useStore,
} from "./store";
import type { Attached, Efforts, Model, Outgoing } from "./types";
import {
  FileTile,
  Icon,
  byPower,
  effortName,
  isCloud,
  modelName,
  useFit,
} from "./ui";

// focusComposer puts the cursor in the message box.
export function focusComposer() {
  document.getElementById("composer")?.focus();
}

// Composer is the message box, a pill as in Muse that floats over the
// chat's foot, with + to add photos and files, and Send, or Stop while the
// chat works and nothing is typed; under it, as in Claude, the model
// button. What's added shows in the pill above the text; an image, PDF or
// text file pasted or dropped on the window is added too. Return sends
// what's typed, and
// what couldn't be sent comes back to the box. A pill above it points to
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
  // The box says where a message goes: to Ollama in the main chat, or in
  // a side chat, as Muse's does.
  const main = useStore((s) => s.app?.main);
  const placeholder =
    !open || open.chat.id === main || open.chat.incognito
      ? "Message Ollama"
      : open.chat.title === "New chat"
        ? "Message in a side chat"
        : `Message in ${open.chat.title}`;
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

  // A message that didn't go comes back to the box.
  useEffect(() => {
    if (!draft) return;
    setText((now) => now || draft);
    takeDraft();
    box.current?.focus();
  }, [draft]);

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
    if (!typed) {
      if (busy && open) stop(open.chat.id);
      return;
    }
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
      className={`pointer-events-none absolute inset-x-0 z-[5] flex flex-col items-center px-6 pb-2 transition-[bottom] duration-500 ease-card *:pointer-events-auto ${centered ? "bottom-[calc(50%-120px)]" : "bottom-0"}`}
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
            placeholder={placeholder}
            aria-label="Message"
            onChange={(e) => setText(e.target.value)}
            onPaste={(e) => {
              const files = [...e.clipboardData.files];
              if (!files.length) return;
              e.preventDefault();
              dropped(files).then(add);
            }}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                if (typed) submit();
              }
            }}
            className="block max-h-[200px] min-w-0 flex-1 resize-none bg-transparent py-[5px] text-[15px] leading-6 text-ink outline-0 placeholder:text-subtle"
          />
          {busy && !typed ? (
            <button
              type="submit"
              title="Stop"
              aria-label="Stop"
              className="grid size-[34px] shrink-0 place-items-center rounded-full bg-ink text-page"
            >
              <Icon name="stop.fill" size={14} weight="bold" />
            </button>
          ) : (
            <button
              type="submit"
              title="Send"
              aria-label="Send"
              className={`grid size-[34px] shrink-0 place-items-center rounded-full transition-colors ${typed ? "bg-ink text-page" : "bg-line2 text-white"}`}
            >
              <Icon name="arrow.up" size={14} weight="bold" />
            </button>
          )}
        </div>
      </div>
      <div className="flex w-full max-w-[712px] justify-end px-2.5 pt-1.5">
        <ModelMenu />
        <ModeMenu />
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
      A card waits for your answer
      <Icon name="arrow.down" size={10} weight="semibold" />
    </button>
  );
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
function ModelMenu() {
  const prefs = useStore((s) => s.app?.prefs);
  const pulls = useStore((s) => s.pulls);
  const [o] = useKept("ollama");
  const [list] = useKept("models");
  const [open, setOpen] = useState(false);
  const [sub, setSub] = useState<"" | "effort" | "more">("");
  const [efforts, setEfforts] = useState<Efforts>({ levels: [] });
  const button = useRef<HTMLButtonElement>(null);
  const menuBox = useRef<HTMLDivElement>(null);
  const subBox = useRef<HTMLDivElement>(null);
  useFit(menuBox, () => button.current, ["top span-left", "bottom span-left"]);
  useFit(subBox, () => menuBox.current?.querySelector("[data-open]"), [
    "right span-top",
    "left span-top",
    "right span-bottom",
    "left span-bottom",
  ]);

  useEffect(() => {
    if (open) refresh("models").catch(() => {});
  }, [open]);

  useEffect(() => {
    if (!prefs?.model) return;
    call<Efforts>("model.efforts", { model: prefs.model })
      .then(setEfforts)
      .catch(() => setEfforts({ levels: [] }));
  }, [prefs?.model]);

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
  // level is how hard the model thinks: as picked, or else as it does
  // unless told, which the button shows in gray when the model thinks.
  const thinks = efforts.levels.some((e) => e !== "off");
  const level = prefs.effort || efforts.default || "";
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
        style={{ anchorName: "--model-button" } as CSSProperties}
        className={`inline-flex h-7 max-w-[280px] items-center gap-1.5 rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`}
      >
        <span className="truncate">{modelName(prefs.model)}</span>
        {thinks && level && (
          <span className="truncate text-muted">{effortName(level)}</span>
        )}
      </button>
      {open && (
        <Layer onClose={close}>
          <Panel
            ref={menuBox}
            anchor="--model-button"
            className="my-1.5 min-w-[240px]"
          >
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
              anchor="--menu-row"
              onHover={() => setSub("effort")}
              onClick={() => setSub("effort")}
            />
            <Rule />
            <Row
              label="More models"
              more
              open={sub === "more"}
              anchor="--menu-row"
              onHover={() => setSub("more")}
              onClick={() => setSub("more")}
            />
          </Panel>
          {sub && (
            <Panel
              ref={subBox}
              anchor="--menu-row"
              className="mx-1 -my-1 max-w-[320px] min-w-[200px]"
            >
              {sub === "effort" &&
                (efforts.levels.length ? efforts.levels : ["off"]).map((e) => (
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

// ModeMenu is the mode button beside the model's, and its menu, after
// Claude's. Auto runs only with a cloud model: its reviewer is in Ollama
// Cloud, and what a model on this computer does stays on it. With one, the
// button says Ask, as Go runs it (Prefs.policy), and Auto waits for a
// cloud model. While the menu's open, a mode's number picks it.
function ModeMenu() {
  const mode = useStore((s) => s.app?.prefs.mode);
  const model = useStore((s) => s.app?.prefs.model ?? "");
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menuBox = useRef<HTMLDivElement>(null);
  useFit(menuBox, () => button.current, ["top span-left", "bottom span-left"]);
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
        style={{ anchorName: "--mode-button" } as CSSProperties}
        className={`inline-flex h-7 items-center rounded-[8px] px-2.5 text-[13.5px] whitespace-nowrap text-ink transition-colors ${open ? "bg-active" : "hover:bg-hover"}`}
      >
        {runs === "auto" ? "Auto" : "Ask"}
      </button>
      {open && (
        <Layer onClose={() => setOpen(false)}>
          <Panel
            ref={menuBox}
            anchor="--mode-button"
            className="my-1.5 w-[300px]"
          >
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
