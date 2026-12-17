import {
  useLayoutEffect,
  useState,
  type ButtonHTMLAttributes,
  type MouseEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { call } from "./bridge";
import { Icon, type Weight } from "./icons";
import type { Attached, Model } from "./types";

// The pieces every screen is made of: icons, pills and
// switches. Anything drawn the same way in two places belongs here.

export { Icon } from "./icons";
export type { Weight } from "./icons";

// Mark is Ollama's llama on a white disc. Its head
// wiggles and its eyes blink when the pointer comes to it.
export function Mark({ size = 28 }: { size?: number }) {
  return (
    <span
      className="group/mark grid shrink-0 place-items-center rounded-full bg-white"
      style={{ width: size, height: size }}
    >
      <span
        className="relative origin-bottom group-hover/mark:animate-wiggle"
        style={{ height: Math.round(size * 0.54) }}
      >
        <img src="/ollama-head.svg" alt="" className="block h-full" />
        <img
          src="/ollama-eyes.svg"
          alt=""
          className="absolute inset-0 h-full origin-[50%_44%] group-hover/mark:animate-blink"
        />
      </span>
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
      className="grid shrink-0 place-items-center rounded-full bg-ink font-semibold text-page uppercase"
      style={{ ...style, fontSize: Math.round(size * 0.42) }}
    >
      {(name || "?")[0]}
    </span>
  );
}

type PillProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  primary?: boolean;
  // href makes it a link that opens in the browser.
  href?: string;
};

// press renders a button, or a link when there's an href.
function press(look: string, { href, children, ...props }: PillProps) {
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

// Pill is a round button, outlined or, when primary, filled black.
export function Pill({ primary, className = "", ...props }: PillProps) {
  return press(
    `inline-block rounded-full border px-3.5 py-1.5 text-[13px] font-medium whitespace-nowrap ${primary ? "border-transparent bg-ink text-page hover:enabled:opacity-90" : "border-line2 bg-page text-ink hover:bg-hover"} ${className}`,
    props,
  );
}

// Button is a settings button, as the old Settings drew it: white and
// outlined, or black when primary.
export function Button({ primary, className = "", ...props }: PillProps) {
  return press(
    `inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-lg border px-3 text-[14px] font-semibold whitespace-nowrap shadow-xs transition-colors disabled:opacity-50 ${primary ? "border-transparent bg-ink text-page hover:enabled:opacity-85" : "border-line2 bg-card text-ink hover:enabled:bg-hover"} ${className}`,
    props,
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
        className={`absolute top-0.5 left-0.5 size-4 rounded-full bg-white shadow-sm transition-transform duration-500 ease-press ${checked ? "translate-x-4" : ""}`}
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

// useFit places a menu anchored to a button or row (CSS anchor
// positioning) in the first of areas where it fits: inside the window, and
// clear of what it's anchored to, which the browser would otherwise slide
// it over. It does what position-try-fallbacks would, but WebKit draws an
// element placed by a fallback without its rounded corners and shadow. A
// menu stays where it is while it still fits there, so it doesn't jump as
// what's in it changes.
export function useFit(
  ref: RefObject<HTMLElement | null>,
  anchor: () => Element | null | undefined,
  areas: string[],
) {
  useLayoutEffect(() => {
    const el = ref.current;
    const a = anchor()?.getBoundingClientRect();
    if (!el || !a) return;
    const fits = () => {
      const r = el.getBoundingClientRect();
      const inside =
        r.top >= 0 &&
        r.left >= 0 &&
        r.bottom <= window.innerHeight &&
        r.right <= window.innerWidth;
      const covers =
        r.left < a.right - 1 &&
        r.right > a.left + 1 &&
        r.top < a.bottom - 1 &&
        r.bottom > a.top + 1;
      return inside && !covers;
    };
    const now = el.style.getPropertyValue("position-area");
    if (areas.includes(now) && fits()) return;
    for (const area of areas) {
      el.style.setProperty("position-area", area);
      if (fits()) return;
    }
    el.style.setProperty("position-area", areas[0]);
  });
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

// modelName is how a model is named: "gemma4:12b" is
// "Gemma 4 (12B)", and "glm-5.3:cloud" is "GLM 5.3".
// isCloud says whether a model runs in Ollama Cloud, by its name.
export const isCloud = (name = "") => /(:cloud|-cloud)$/.test(name);

export function modelName(raw = ""): string {
  const [base, tag = ""] = raw.replace(/(:cloud|-cloud)$/, "").split(":");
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

export function shortTime(at?: number | string): string {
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

// period is when a chat was last used, as the drawer heads it: Today,
// Yesterday, Previous 7 days, Previous 30 days, then the month this year,
// then the year.
export function period(at: number | string): string {
  const d = new Date(at);
  const midnight = (t: Date) =>
    new Date(t.getFullYear(), t.getMonth(), t.getDate()).getTime();
  const days = Math.round((midnight(new Date()) - midnight(d)) / 864e5);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7) return "Previous 7 days";
  if (days < 30) return "Previous 30 days";
  if (d.getFullYear() === new Date().getFullYear())
    return d.toLocaleDateString([], { month: "long" });
  return String(d.getFullYear());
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
