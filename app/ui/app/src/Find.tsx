import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { focusComposer } from "./Composer";
import { IconButton } from "./ui";

// Find is find in the page: a glass box at the window's top right that
// highlights each match of what's typed in what's showing, the chat and
// the panel beside it alike, and steps through them. ⌘F opens it (Ctrl+F on
// Windows), ⌘G and ⇧⌘G step through the matches, as do Return and Shift-Return in the box, and Escape closes
// it. Every match is lightly highlighted and the current one strongly.
// Nothing dims.

let open = false;
let request = { query: "", n: 0 };
const subscribers = new Set<() => void>();
function set(next: boolean) {
  open = next;
  request = { ...request, n: request.n + 1 };
  for (const s of subscribers) s();
}

export const findOpen = () => open;

export function openFind(query = "") {
  request = { query, n: request.n };
  set(true);
}

export function closeFind() {
  set(false);
  clear();
  if (!document.querySelector("[data-layer]")) focusComposer();
}

let stepper: (by: number) => void = () => openFind();
export function findStep(by: number) {
  if (!open) return openFind();
  stepper(by);
}

export function Find() {
  const shown = useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => open,
  );
  const n = useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => request.n,
  );
  const input = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [count, setCount] = useState({ count: 0, index: 0 });

  // Opening the box, again or with a selection, selects what's in it.
  useEffect(() => {
    if (!shown) return;
    if (request.query) setQuery(request.query);
    input.current?.focus();
    input.current?.select();
  }, [shown, n]);

  useEffect(() => {
    if (!shown) return;
    stepper = (by) => setCount(find(query, by));
    setCount(find(query, 0));
    watch(query, setCount);
    return () => {
      found.observer?.disconnect();
      found.resizer?.disconnect();
    };
  }, [shown, query]);

  if (!shown) return null;
  return (
    <div
      role="search"
      className="glass find-corner fixed z-[65] flex origin-top-right animate-grow items-center gap-0.5 rounded-[18px] p-1.5"
    >
      <span className="relative mr-1">
        <input
          ref={input}
          type="text"
          value={query}
          placeholder="Find in page"
          aria-label="Find in page"
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              findStep(e.shiftKey ? -1 : 1);
            } else if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              closeFind();
            }
          }}
          className="h-[30px] w-[230px] rounded-[10px] border border-line2 bg-page pr-[70px] pl-3 text-[14px] text-ink outline-none transition-[border-color,box-shadow] duration-150 focus:border-blue focus:shadow-[0_0_0_3px_rgba(37,99,235,0.15)]"
        />
        <span
          aria-live="polite"
          className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 text-[12px] text-muted tabular-nums"
        >
          {!query
            ? ""
            : count.count
              ? `${count.index}/${count.count}`
              : "No results"}
        </span>
      </span>
      {(
        [
          ["arrow.up", "Previous match", -1, "medium"],
          ["arrow.down", "Next match", 1, "medium"],
        ] as const
      ).map(([icon, label, by, weight]) => (
        <IconButton
          key={label}
          icon={icon}
          size={13}
          weight={weight}
          label={label}
          disabled={!count.count}
          onClick={() => findStep(by)}
          className="size-[30px] hover:enabled:bg-glass-active"
        />
      ))}
      <IconButton
        icon="xmark"
        size={12}
        weight="semibold"
        label="Close"
        onClick={closeFind}
        className="size-[30px] hover:enabled:bg-glass-active"
      />
    </div>
  );
}

// What's been found: every match as a range, and the current one.
const found = {
  query: "",
  ranges: [] as Range[],
  index: -1,
  observer: null as MutationObserver | null,
  resizer: null as ResizeObserver | null,
  timer: 0,
};

// roots are what's showing: the chat and the panel beside it, or a page.
function roots(): Element[] {
  const all = [...document.querySelectorAll("[data-find]")].filter((r) =>
    r.checkVisibility(),
  );
  return all.length ? all : [document.body];
}

function find(query: string, step: number) {
  if (query !== found.query || step === 0) {
    found.query = query;
    found.ranges = query ? matches(roots(), query) : [];
    found.index = firstOnScreen();
  } else if (found.ranges.length) {
    found.index =
      (found.index + step + found.ranges.length) % found.ranges.length;
  }
  paint();
  reveal();
  return { count: found.ranges.length, index: found.index + 1 };
}

function clear() {
  found.query = "";
  found.ranges = [];
  found.index = -1;
  found.observer?.disconnect();
  found.resizer?.disconnect();
  paint();
}

function matches(roots: Element[], query: string) {
  const out: Range[] = [];
  for (const root of roots) out.push(...matchesIn(root, query, out.length));
  return out;
}

function matchesIn(root: Element, query: string, had: number) {
  const needle = query.toLocaleLowerCase();
  const out: Range[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => {
      const p = n.parentElement;
      if (!p || p.closest("[hidden], textarea, input, select, [role=search]"))
        return NodeFilter.FILTER_REJECT;
      return p.getClientRects().length
        ? NodeFilter.FILTER_ACCEPT
        : NodeFilter.FILTER_REJECT;
    },
  });
  // Its colors cut code into pieces, so a block of it is searched as one.
  const runs: Text[][] = [];
  let block: Element | null = null;
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const pre = n.parentElement!.closest("pre");
    if (pre && pre === block) runs[runs.length - 1].push(n as Text);
    else runs.push([n as Text]);
    block = pre;
  }
  for (const run of runs) {
    const text = run
      .map((t) => t.data)
      .join("")
      .toLocaleLowerCase();
    for (
      let i = text.indexOf(needle);
      i >= 0 && had + out.length < 1000;
      i = text.indexOf(needle, i + needle.length)
    ) {
      const r = document.createRange();
      r.setStart(...place(run, i));
      r.setEnd(...place(run, i + query.length - 1, 1));
      out.push(r);
    }
  }
  return out;
}

// place is the piece of a run that has its character at i, and where in it,
// or so much after.
function place(run: Text[], i: number, after = 0): [Text, number] {
  let n = 0;
  while (i >= run[n].length && n < run.length - 1) i -= run[n++].length;
  return [run[n], Math.min(i + after, run[n].length)];
}

// firstOnScreen is the first match below the top of what's showing, so a
// search starts where the person is reading.
function firstOnScreen() {
  if (!found.ranges.length) return -1;
  const i = found.ranges.findIndex((r) => r.getBoundingClientRect().top >= 110);
  return i < 0 ? 0 : i;
}

// paint marks every match, and the current one more strongly, with boxes in
// the match's scroller, so they scroll with the text and fade under the
// window's top and the message box as it does. They multiply with dark
// text, which stays black on yellow, and lighten what's under light text, in
// dark mode, to white on amber. (CSS highlights would be simpler,
// but WebKit doesn't reliably repaint them when they change.)
function paint() {
  for (const layer of document.querySelectorAll("[data-find-marks]"))
    layer.remove();
  const layers = new Map<Element, { box: DOMRect; layer: HTMLElement }>();
  found.ranges.forEach((r, i) => {
    const host = scroller(r.startContainer.parentElement);
    if (!layers.has(host)) {
      if (getComputedStyle(host).position === "static")
        host.classList.add("relative");
      const layer = document.createElement("div");
      layer.dataset.findMarks = "";
      layer.className = "pointer-events-none absolute top-0 left-0";
      layers.set(host, { box: host.getBoundingClientRect(), layer });
    }
    const { box, layer } = layers.get(host)!;
    const x = host.scrollLeft - box.left - host.clientLeft;
    const y = host.scrollTop - box.top - host.clientTop;
    const now = i === found.index;
    // The person's messages are over the rest, and so are their marks.
    const over = r.startContainer.parentElement!.closest(".dissolves");
    const look = light(r.startContainer.parentElement!)
      ? `mix-blend-lighten ${now ? "bg-[rgb(160,76,8)]" : "bg-[rgb(100,62,8)]"}`
      : `mix-blend-multiply ${now ? "bg-[rgb(250,204,21)]" : "bg-[rgba(250,204,21,0.4)]"}`;
    for (const rect of joined(r.getClientRects())) {
      const mark = document.createElement("div");
      mark.className = `absolute rounded-[3px] ${look} ${over ? "z-[2]" : ""}`;
      Object.assign(mark.style, {
        left: `${rect.left + x}px`,
        top: `${rect.top + y}px`,
        width: `${rect.width}px`,
        height: `${rect.height}px`,
      });
      layer.append(mark);
    }
  });
  for (const [host, { layer }] of layers) host.append(layer);
}

// joined makes one box of those side by side, as a match in colored code has
// one for each color.
function joined(rects: DOMRectList) {
  const out: DOMRect[] = [];
  for (const r of rects) {
    if (!r.width || !r.height) continue;
    const last = out[out.length - 1];
    if (last && Math.abs(last.top - r.top) < 1 && last.right > r.left - 1)
      last.width = r.right - last.left;
    else out.push(r);
  }
  return out;
}

// light says an element's text is light, on something dark.
function light(e: Element) {
  const [r, g, b] = getComputedStyle(e)
    .color.match(/[\d.]+/g)!
    .map(Number);
  return r + g + b > 382;
}

// scroller is the element that scrolls e, or what it's showing in if
// nothing does.
function scroller(e: Element | null): Element {
  for (let s = e; s && s !== document.body; s = s.parentElement) {
    const style = getComputedStyle(s);
    if (/(auto|scroll)/.test(style.overflowY + style.overflowX)) return s;
  }
  return e?.closest("[data-find]") ?? document.body;
}

// The marks move when the text does: as the window or the chat column
// resizes, and as a message finishes animating in.
let repaint = 0;
function paintSoon() {
  if (!found.ranges.length || repaint) return;
  repaint = requestAnimationFrame(() => {
    repaint = 0;
    paint();
  });
}
document.addEventListener("animationend", paintSoon, true);
document.addEventListener("transitionend", paintSoon, true);

// reveal scrolls the current match into the middle of what's showing,
// unless it's already well inside it.
function reveal() {
  const r = found.ranges[found.index];
  if (!r) return;
  let s = r.startContainer.parentElement;
  while (
    s &&
    !(
      s.scrollHeight > s.clientHeight &&
      /(auto|scroll)/.test(getComputedStyle(s).overflowY)
    )
  )
    s = s.parentElement;
  if (!s) return;
  const box = r.getBoundingClientRect();
  const view = s.getBoundingClientRect();
  const composer =
    document.getElementById("composer")?.closest("form")?.offsetHeight ?? 0;
  if (box.top > view.top + 120 && box.bottom < view.bottom - composer - 40)
    return;
  s.scrollBy({
    top: box.top - (view.top + view.height / 2),
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "auto"
      : "smooth",
  });
}

// watch searches again as what's showing changes, such as while a reply
// streams in, and shows the new count.
function watch(
  query: string,
  show: (c: { count: number; index: number }) => void,
) {
  found.observer?.disconnect();
  found.resizer?.disconnect();
  if (!query) return;
  found.resizer = new ResizeObserver(paintSoon);
  for (const root of roots()) found.resizer.observe(root);
  found.observer = new MutationObserver((records) => {
    if (records.every(ownMarks)) return;
    clearTimeout(found.timer);
    found.timer = window.setTimeout(() => {
      if (!found.query) return;
      const at = found.index;
      found.ranges = matches(roots(), found.query);
      found.index = found.ranges.length
        ? Math.min(Math.max(at, 0), found.ranges.length - 1)
        : -1;
      paint();
      show({ count: found.ranges.length, index: found.index + 1 });
    }, 150);
  });
  found.observer.observe(document.body, {
    childList: true,
    subtree: true,
    characterData: true,
  });
}

// ownMarks is whether a change to the page is only paint adding or
// removing its marks.
function ownMarks(record: MutationRecord) {
  const nodes = [...record.addedNodes, ...record.removedNodes];
  return (
    record.type === "childList" &&
    nodes.length > 0 &&
    nodes.every((n) => (n as HTMLElement).dataset?.findMarks !== undefined)
  );
}
