import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type AnimationEvent,
  type ButtonHTMLAttributes,
  type MouseEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { call } from "./bridge";
import { Icon, type Weight } from "./icons";
import type { Attached, Model, Pull, Summary } from "./types";

// The pieces every screen is made of: icons, pills and
// switches. Anything drawn the same way in two places belongs here.

export { Icon } from "./icons";
export type { Weight } from "./icons";

// useName is how a chat's title shows: "New chat" while its model names it,
// rather than the first message, and then the name it gets sweeps in from
// the left (sweep in index.css).
export function useName(chat?: Summary) {
  const was = useRef(chat?.naming);
  const [sweep, setSweep] = useState(false);
  useLayoutEffect(() => {
    if (was.current && !chat?.naming) setSweep(true);
    was.current = chat?.naming;
  }, [chat?.naming]);
  return {
    text: chat?.naming ? "New chat" : (chat?.title ?? ""),
    sweep: sweep ? "sweep" : "",
    onAnimationEnd: (e: AnimationEvent) =>
      e.animationName === "sweep" && setSweep(false),
  };
}

// Mark is Ollama's logo, size tall: a black line with a white fill, in dark
// mode too, in no container and with nothing within half its width. It blinks
// when the pointer comes to it, and alive, now and then too.
export function Mark({ size, alive }: { size: number; alive?: boolean }) {
  return (
    <span
      className="group/mark relative block w-fit shrink-0"
      style={{ height: size }}
    >
      <img src="/ollama-head.svg" alt="" className="block h-full" />
      <img
        src="/ollama-eyes.svg"
        alt=""
        className={`absolute inset-0 h-full origin-[50%_44%] group-hover/mark:animate-blink ${alive ? "animate-blinks motion-reduce:animate-none" : ""}`}
      />
    </span>
  );
}

// Avatar is the person's picture on ollama.com, or their initial when they
// have none or it won't load.
export function Avatar({
  src,
  name,
  size,
}: {
  src?: string;
  name?: string;
  size: number;
}) {
  const [failed, setFailed] = useState("");
  const style = { width: size, height: size };
  if (src && failed !== src) {
    return (
      <img
        src={src}
        alt=""
        draggable={false}
        onError={() => setFailed(src)}
        className="shrink-0 rounded-full bg-hover object-cover"
        style={style}
      />
    );
  }
  return (
    <span
      className="grid shrink-0 place-items-center rounded-full bg-ink/12 font-semibold text-ink uppercase"
      style={{ ...style, fontSize: Math.round(size * 0.42) }}
    >
      {(name || "?")[0]}
    </span>
  );
}

// copy puts text on the clipboard.
export function copy(text: string) {
  navigator.clipboard?.writeText(text).catch(() => {
    const t = document.createElement("textarea");
    t.value = text;
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  });
}

// CopyButton copies text, and says it did with a check mark for a moment.
export function CopyButton({
  text,
  label = "Copy",
  className = "",
}: {
  text: string | (() => string);
  label?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(t);
  }, [copied]);
  return (
    <button
      type="button"
      title={copied ? "Copied" : label}
      aria-label={copied ? "Copied" : label}
      onClick={() => {
        copy(typeof text === "string" ? text : text());
        setCopied(true);
      }}
      className={`grid size-6 place-items-center rounded-[6px] text-muted hover:bg-hover hover:text-ink ${className}`}
    >
      <Icon
        name={copied ? "checkmark" : "square.on.square"}
        size={11.5}
        weight={copied ? "semibold" : "regular"}
      />
    </button>
  );
}

// askCard is how what waits for the person looks, in the chat.
export const askCard =
  "w-full rounded-[18px] border border-line2 bg-page shadow-[0_2px_10px_rgba(0,0,0,0.05)]";

type PillProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  primary?: boolean;
  // href makes it a link that opens in the browser.
  href?: string;
};

// Pill is a round button, outlined or, when primary, filled black, or a link
// that looks like one when there's an href.
export function Pill({
  primary,
  className = "",
  href,
  children,
  ...props
}: PillProps) {
  const look = `inline-block rounded-full border px-3.5 py-1.5 text-[13px] font-medium whitespace-nowrap ${primary ? "border-transparent bg-ink text-page hover:opacity-90" : "border-line2 bg-page text-ink hover:bg-hover"} ${className}`;
  return href ? (
    <a href={href} target="_blank" rel="noreferrer" className={look}>
      {children}
    </a>
  ) : (
    <button type="button" className={look} {...props}>
      {children}
    </button>
  );
}

export function IconButton({
  icon,
  label,
  size = 15,
  weight = "regular",
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  icon: string;
  label: string;
  size?: number;
  weight?: Weight;
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      className={`relative grid size-[34px] place-items-center rounded-[10px] text-text2 hover:enabled:bg-hover ${className}`}
      {...props}
    >
      <Icon name={icon} size={size} weight={weight} />
    </button>
  );
}

export function Switch({
  checked,
  onChange,
  disabled,
  label,
}: {
  checked: boolean;
  onChange(on: boolean): void;
  disabled?: boolean;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors disabled:opacity-40 ${checked ? "bg-blue" : "bg-black/15 dark:bg-white/20"}`}
    >
      <span
        className={`absolute top-0.5 left-0.5 size-4 rounded-full bg-white shadow-sm transition-transform duration-200 ease-out ${checked ? "translate-x-4" : ""}`}
      />
    </button>
  );
}

export function Spinner({ small }: { small?: boolean }) {
  return (
    <span
      className={`inline-block animate-spin rounded-full border-line2 border-t-text2 ${small ? "size-[11px] border-[1.5px]" : "size-3.5 border-2"}`}
    />
  );
}

// Progress is how far a download has got: a bar, and how much of it.
export function Progress({ pull: { completed = 0, total } }: { pull: Pull }) {
  const gb = (n: number) => (n / 1e9).toFixed(1);
  return (
    <div className="flex min-w-0 flex-1 items-center gap-3 text-[13px] whitespace-nowrap text-muted tabular-nums">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-active">
        <div
          className="h-full rounded-full bg-ink transition-[width] duration-300"
          style={{ width: `${total ? (100 * completed) / total : 0}%` }}
        />
      </div>
      <span className="@max-[400px]:hidden">
        {total ? `${gb(completed)} of ${gb(total)} GB` : "Starting\u2026"}
      </span>
    </div>
  );
}

// Tag is a small pill: the model a turn ran on, or a folder.
export function Tag({
  icon,
  cloud,
  children,
  title,
}: {
  icon?: string;
  cloud?: boolean;
  children: ReactNode;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 rounded-full px-2 py-[3px] text-[11.5px] font-medium whitespace-nowrap ${cloud ? "bg-cyan-bg text-cyan" : "bg-hover text-text2"}`}
    >
      {icon && <Icon name={icon} size={10} weight="semibold" />}
      {children}
    </span>
  );
}

// Where is where a menu opens: above or below what opened it, from its left
// edge (start) or its right (end), or beside it, as a submenu does.
type Where = "above start" | "above end" | "below start" | "beside";

// usePlace puts a menu by what opened it, as it opens, and there it stays:
// the button springs back from the click, but the menu doesn't move with it,
// and one that grows does so away from the button. It goes on the other side
// where it wouldn't fit, and opens again in place as what it's of changes.
export function usePlace(
  ref: RefObject<HTMLElement | null>,
  opener: () => Element | null | undefined,
  where: Where,
  of: unknown = true,
) {
  useLayoutEffect(() => {
    const place = () => {
      const el = ref.current;
      const from = opener() as HTMLElement | null;
      if (!el || !from) return;
      // Where the button is when it isn't pressed, which shrinks it about its
      // middle.
      const r = from.getBoundingClientRect();
      const wide = from.offsetWidth / 2;
      const tall = from.offsetHeight / 2;
      const x = (r.left + r.right) / 2;
      const y = (r.top + r.bottom) / 2;
      const [left, right, top, bottom] = [
        x - wide,
        x + wide,
        y - tall,
        y + tall,
      ];
      const [w, h] = [el.offsetWidth, el.offsetHeight];
      const [W, H] = [window.innerWidth, window.innerHeight];
      const edge = 8;
      const at = { left: "auto", right: "auto", top: "auto", bottom: "auto" };
      // It grows from the side by what opened it.
      let origin = "top left";
      const px = (n: number) => Math.round(Math.max(edge, n)) + "px";
      if (where === "beside") {
        // Over its menu's edge, with no gap for the page to show through.
        if (right + 2 + w + edge <= W) at.left = px(right + 2);
        else if (left - 2 - w >= edge) at.right = px(W - left + 2);
        else at.right = px(edge);
        if (at.right !== "auto") origin = "top right";
        // From its row down, or moved up just enough to fit, as the Mac's
        // submenus are.
        at.top = px(Math.min(top - 4, H - h - edge));
      } else {
        const gap = 6;
        const fitsAbove = top - gap - h >= edge;
        const fitsBelow = bottom + gap + h + edge <= H;
        const above = where.startsWith("above")
          ? fitsAbove || !fitsBelow
          : !fitsBelow && fitsAbove;
        if (above) at.bottom = px(H - top + gap);
        else at.top = px(bottom + gap);
        if (where.endsWith("end"))
          at.right = px(Math.min(W - right, W - w - edge));
        else at.left = px(Math.min(left, W - w - edge));
        origin = `${above ? "bottom" : "top"} ${where.endsWith("end") ? "right" : "left"}`;
      }
      Object.assign(el.style, at, { transformOrigin: origin });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [of]);
}

// Veils are what's scrolled under the window's top fading away, at the start
// of what scrolls: one softly over what's there, and one over the person's
// messages too, which are over the first and dissolve by themselves.
export function Veils() {
  return (
    <>
      <div className="pointer-events-none sticky top-0 z-[1] h-0">
        <div className="veil absolute inset-x-0 top-0 h-[calc(var(--bar)+28px)] [--from:calc(var(--bar)-16px)] [--soft:44px]" />
      </div>
      <div className="pointer-events-none sticky top-0 z-[3] h-0">
        <div className="veil absolute inset-x-0 top-0 h-(--bar) [--from:calc(var(--bar)-16px)] [--soft:14px]" />
      </div>
    </>
  );
}

// Page is Settings, Models or Apps, which scroll under the window's top as a
// chat does. A pixel taller than the view, so a short one bounces too.
export function Page({ children }: { children: ReactNode }) {
  return (
    <section data-find className="beside min-w-0 flex-1 overflow-y-auto">
      <Veils />
      <div className="min-h-[calc(100%+1px)]">{children}</div>
    </section>
  );
}

// drag lets an empty part of the page move the window, as a title bar
// does: spread it on the element. Clicks on controls inside still work.
export const drag = {
  onMouseDown(e: MouseEvent) {
    if (e.button === 0 && e.target === e.currentTarget && e.detail === 1) {
      call("window.drag").catch(() => {});
    }
  },
  onDoubleClick(e: MouseEvent) {
    if (e.target === e.currentTarget) call("window.zoom").catch(() => {});
  },
};

const special: Record<string, string> = {
  gpt: "GPT",
  oss: "OSS",
  glm: "GLM",
  deepseek: "DeepSeek",
  minimax: "MiniMax",
  pplx: "Perplexity",
  mimo: "MiMo",
  hy4: "HY4",
};
const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

// isCloud says whether a model runs in Ollama Cloud, by its name.
export const isCloud = (name = "") => /(:cloud|-cloud)$/.test(name);

// modelName is how a model is named: "gemma4:12b" is "Gemma 4 (12B)",
// "glm-5.4:cloud" is "GLM 5.4", and "hf.co/someone/Tuned-8B-GGUF:Q4_K_M" is
// "Tuned 8B".
export function modelName(raw = ""): string {
  const [name, tag = ""] = raw.replace(/(:cloud|-cloud)$/, "").split(":");
  const base = name.replace(/^.*\/|-gguf$/gi, "");
  let family = base
    .split("-")
    .map((t) => {
      if (special[t]) return special[t];
      const m = /^([a-z]{3,})(\d[\d.]*)$/.exec(t);
      if (m) return (special[m[1]] ?? capital(m[1])) + " " + m[2];
      return capital(t);
    })
    .join(" ");
  if (base === "gpt-oss") family = "GPT-OSS";
  const size = tag.split("-").find((t) => /^e?\d+(\.\d+)?[bm]$/.test(t));
  return size ? `${family} (${size.toUpperCase()})` : family;
}

export function effortName(e = ""): string {
  return e === "xhigh" ? "Extra high" : capital(e);
}

// base is a path's last part, on Windows as on a Mac.
export function base(path = ""): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? "";
}

// tilde is a folder with the home folder as ~.
export function tilde(path: string, home = ""): string {
  if (!home || !path.startsWith(home)) return path;
  const rest = path.slice(home.length);
  return !rest || /^[\\/]/.test(rest) ? "~" + rest : path;
}

// tokens is a number of tokens, as 820, 12.4K or 1M.
export function tokens(n: number, k = 1000): string {
  if (n < k) return String(n);
  const [by, unit] = n < k * (k - 0.5) ? [k, "K"] : [k * k, "M"];
  const x = n / by;
  return (x < 100 ? x.toFixed(1).replace(/\.0$/, "") : x.toFixed(0)) + unit;
}

// when is a day and time, as between the messages of a chat: Today 8:44
// PM, then Yesterday, then the date.
export function when(at: number): string {
  const then = new Date(at);
  const day = (back: number) => {
    const d = new Date();
    d.setDate(d.getDate() - back);
    return d.toDateString();
  };
  const name =
    then.toDateString() === day(0)
      ? "Today"
      : then.toDateString() === day(1)
        ? "Yesterday"
        : then.toLocaleDateString([], {
            weekday: "short",
            month: "short",
            day: "numeric",
          });
  return `${name} ${shortTime(at)}`;
}

function shortTime(at?: number | string): string {
  if (!at) return "";
  return new Date(at).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

// ago is how long ago something was, as a person would say it: Just now,
// 5 min ago, 3 hr ago, Yesterday, then the date.
export function ago(at?: number | string): string {
  if (!at) return "";
  const then = new Date(at);
  const mins = Math.floor((Date.now() - then.getTime()) / 60000);
  if (mins < 1) return "Just now";
  if (mins < 60) return `${mins} min ago`;
  if (then.toDateString() === new Date().toDateString()) {
    return `${Math.floor(mins / 60)} hr ago`;
  }
  const yesterday = new Date();
  yesterday.setDate(yesterday.getDate() - 1);
  if (then.toDateString() === yesterday.toDateString()) return "Yesterday";
  return then.toLocaleDateString([], { month: "short", day: "numeric" });
}

// byPower ranks models by how capable they are, most first, as near as
// their size tells: a model's parameters are most of its size. Models in
// Ollama Cloud come first, since they are far bigger than any that runs
// here, in the order Ollama recommends them; then those that run here,
// the biggest first.
export function byPower(models: Model[]): Model[] {
  return models
    .map((m, i) => ({ m, i }))
    .sort(
      (a, b) =>
        Number(b.m.cloud) - Number(a.m.cloud) ||
        (a.m.cloud ? 0 : (b.m.size ?? 0) - (a.m.size ?? 0)) ||
        a.i - b.i,
    )
    .map(({ m }) => m);
}

// FileTile is a file as a tile: an image's small copy, or a card that
// says what the file is.
export function FileTile({ file }: { file: Attached }) {
  if (file.thumb) {
    return (
      <img
        src={file.thumb}
        alt={file.name}
        title={file.name}
        className="size-14 rounded-[12px] border border-line object-cover"
      />
    );
  }
  const dot = file.name.lastIndexOf(".");
  const kind = dot > 0 ? file.name.slice(dot + 1).toUpperCase() : "File";
  return (
    <div
      title={file.path ?? file.name}
      className="flex h-14 max-w-[220px] items-center gap-2.5 rounded-[12px] border border-line bg-page pr-3.5 pl-2.5"
    >
      <span className="grid size-9 shrink-0 place-items-center rounded-[9px] bg-hover text-muted">
        <Icon name="doc" size={16} />
      </span>
      <span className="flex min-w-0 flex-col">
        <span className="truncate text-[13px] leading-[18px] text-ink">
          {file.name}
        </span>
        <span className="text-[11.5px] leading-4 text-muted">{kind}</span>
      </span>
    </div>
  );
}
