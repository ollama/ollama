import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { focusComposer } from "./store";
import { IconButton } from "./ui";

// Find is find in the page: a glass box at the window's top right that
// highlights each match of what's typed in what's showing, the chat and
// the panel beside it alike, and steps through them. ⌘F opens it (Ctrl+F on
// Windows), ⌘G and ⇧⌘G step through the matches, as do Return and
// Shift-Return in the box, and Escape closes it. Every match is lightly
// highlighted and the current one strongly. Nothing dims.
//
// Typing goes to the match closest to where the person was as they began, so
// the page moves only when there's none on screen, once they pause, and not at
// all as the box opens with what was last looked for still in it.

let box = { open: false, query: "", n: 0 };
const subscribers = new Set<() => void>();
function set(next: Partial<typeof box>) {
  box = { ...box, ...next };
  for (const s of subscribers) s();
}

export const findOpen = () => box.open;

export function openFind(query = "") {
  found.go = query ? "now" : "later";
  forget();
  set({ open: true, query: query || box.query, n: box.n + 1 });
}

export function closeFind() {
  set({ open: false });
  clear();
  if (!document.querySelector("[data-layer]")) focusComposer();
}

let stepper: (by: number) => void = () => openFind();
export function findStep(by: number) {
  if (!box.open) return openFind();
  stepper(by);
}

export function Find() {
  const {
    open: shown,
    query,
    n,
  } = useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => box,
  );
  const input = useRef<HTMLInputElement>(null);
  const [count, setCount] = useState({ count: 0, index: 0 });

  // Opening the box, again or with a selection, selects what's in it.
  useEffect(() => {
    if (!shown) return;
    input.current?.focus();
    input.current?.select();
  }, [shown, n]);

  useEffect(() => {
    if (!shown) return;
    stepper = (by) => setCount(step(by));
    setCount(find(query));
    watch(setCount);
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
          onChange={(e) => {
            found.go = "soon";
            set({ query: e.target.value });
          }}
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
          className="h-[30px] w-[230px] rounded-[10px] border border-line2 bg-page pr-[84px] pl-3 text-[14px] text-ink outline-none transition-[border-color,box-shadow] duration-150 focus:border-blue focus:shadow-[0_0_0_3px_rgba(37,99,235,0.15)]"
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

// A Match is where one starts and ends. It's made a range only to measure it:
// the browser keeps every range up to date, and there can be thousands.
type Place = [Text, number];
type Match = { start: Place; end: Place };

// What's been found: every match, and the current one.
const found = {
  query: "",
  all: [] as Match[],
  index: -1,
  // What's showing, with the matches in it, from first to before end.
  parts: [] as { view: Element; first: number; end: number }[],
  // Where each view was as the person began, and the match they stepped to.
  from: new Map<Element, number>(),
  at: undefined as Match | undefined,
  // When the page goes to the match it's at: now, soon, when the person pauses,
  // or later, when they step. And whether it has.
  go: "later" as "now" | "soon" | "later",
  went: false,
  going: 0,
  // Where each view was when the marks were made.
  painted: new Map<Element, number>(),
  observer: null as MutationObserver | null,
  resizer: null as ResizeObserver | null,
  timer: 0,
};

// roots are what's showing: the chat and the panel beside it, or a page.
function roots(): Element[] {
  const all = [...document.querySelectorAll("[data-find]")].filter(
    (r) => r.getClientRects().length > 0,
  );
  return all.length ? all : [document.body];
}

function scan(query: string) {
  found.query = query;
  found.all = [];
  found.parts = roots().map((root) => {
    const first = found.all.length;
    if (query) found.all.push(...matchesIn(root, query));
    let view: Element | null = root;
    while (view && !scrolls(view)) view = view.parentElement;
    view ??= document.documentElement;
    if (query && !found.from.has(view)) found.from.set(view, view.scrollTop);
    return { view, first, end: found.all.length };
  });
}

const total = () => ({ count: found.all.length, index: found.index + 1 });

function find(query: string) {
  scan(query);
  const kept = same(found.at);
  found.index = kept < 0 ? closest() : kept;
  found.went = false;
  clearTimeout(found.going);
  if (found.go === "now") reveal();
  if (found.go === "soon") found.going = window.setTimeout(reveal, 300);
  paint();
  return total();
}

function step(by: number) {
  const n = found.all.length;
  if (!n) return total();
  // If the page hasn't gone to the match it's at yet, that's the first step.
  if (found.went || !connected(found.all[found.index]) || onScreen(found.index))
    found.index = (found.index + by + n) % n;
  clearTimeout(found.going);
  forget();
  found.at = found.all[found.index];
  reveal();
  paint();
  return total();
}

function clear() {
  clearTimeout(found.going);
  found.observer?.disconnect();
  found.resizer?.disconnect();
  scan("");
  forget();
  found.index = -1;
  paint();
}

// forget has the next letter start from what's showing then, as when the
// person has scrolled or stepped there.
function forget() {
  found.from.clear();
  found.at = undefined;
}
for (const moved of ["wheel", "pointerdown"])
  document.addEventListener(
    moved,
    (e) => {
      if (!(e.target as Element).closest?.("[role=search]")) forget();
    },
    { capture: true, passive: true },
  );

// same is the match that starts where m does.
const same = (m?: Match) =>
  m
    ? found.all.findIndex(
        (o) => o.start[0] === m.start[0] && o.start[1] === m.start[1],
      )
    : -1;

// What isn't looked in: what's typed, the box itself, what shows only under the
// pointer, such as a reply's time, and a formula's copy for screen readers.
const skipped =
  "[hidden], textarea, input, select, [role=search], [data-aside], .katex-mathml";
const blocks = "pre, p, h1, h2, h3, h4, h5, h6, li, th, td, .katex-display";

function visibleText(node: Node, breakOn?: string, visible?: Set<Element>) {
  if (node.nodeType === Node.ELEMENT_NODE) {
    const el = node as Element;
    if (el.matches(skipped)) return NodeFilter.FILTER_REJECT;
    return breakOn && el.matches(breakOn) && el.getClientRects().length
      ? NodeFilter.FILTER_ACCEPT
      : NodeFilter.FILTER_SKIP;
  }
  const p = node.parentElement;
  if (!p) return NodeFilter.FILTER_REJECT;
  if (visible?.has(p)) return NodeFilter.FILTER_ACCEPT;
  if (p.closest(skipped) || !p.getClientRects().length)
    return NodeFilter.FILTER_REJECT;
  visible?.add(p);
  return NodeFilter.FILTER_ACCEPT;
}

export function matchesIn(root: Element, query: string): Match[] {
  const needle = query.toLocaleLowerCase();
  if (!needle) return [];
  const out: Match[] = [];
  // A code element can have a rectangle for every line. Measure it
  // once per scan, even when many text nodes share it.
  const visible = new Set<Element>();
  const walker = document.createTreeWalker(
    root,
    NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
    { acceptNode: (n) => visibleText(n, "br, .katex-display", visible) },
  );
  // Inline formatting and syntax highlighting split a phrase across text
  // nodes. Search them together, but only within the same block.
  const runs: Text[][] = [];
  let block: Element | null = null;
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (n.nodeType !== Node.TEXT_NODE) {
      block = null;
      continue;
    }
    const current = n.parentElement!.closest(blocks);
    if (current && current === block) runs[runs.length - 1].push(n as Text);
    else runs.push([n as Text]);
    block = current;
  }
  for (const run of runs) {
    const source = run.map((t) => t.data).join("");
    const text = source.toLocaleLowerCase();
    let i = text.indexOf(needle);
    if (i < 0) continue;
    const offsets =
      text.length === source.length ? null : originalOffsets(source);
    const start = places(run);
    const end = places(run);
    for (; i >= 0; i = text.indexOf(needle, i + needle.length)) {
      const last = i + needle.length - 1;
      out.push({
        start: start(offsets ? offsets.start[i] : i),
        end: end(offsets ? offsets.end[last] : last, 1),
      });
    }
  }
  return out;
}

// Lowercasing can change the number of UTF-16 units (e.g. İ becomes i
// plus a dot). Map a match touching a resized grapheme to its whole span.
function originalOffsets(source: string) {
  const start: number[] = [];
  const end: number[] = [];
  for (const { segment, index } of new Intl.Segmenter().segment(source)) {
    const length = segment.toLocaleLowerCase().length;
    for (let i = 0; i < length; i++) {
      start.push(length === segment.length ? index + i : index);
      end.push(
        length === segment.length ? index + i : index + segment.length - 1,
      );
    }
  }
  return { start, end };
}

// Matches come in order. Walk the run once for each endpoint, since
// consecutive matches can expand to cover the same grapheme.
function places(run: Text[]) {
  let n = 0;
  let from = 0;
  return (i: number, after = 0): Place => {
    while (n < run.length - 1 && from + run[n].length <= i)
      from += run[n++].length;
    return [run[n], Math.min(i - from + after, run[n].length)];
  };
}

const connected = ({ start, end }: Match) =>
  start[0].isConnected && end[0].isConnected;

function range({ start, end }: Match) {
  const r = document.createRange();
  r.setStart(start[0], Math.min(start[1], start[0].length));
  r.setEnd(end[0], Math.min(end[1], end[0].length));
  return r;
}

// matchRects returns client rects for the visible text nodes in a match.
// Measuring each text node skips wrapper boxes (such as padded links or inline
// code) that Range.getClientRects includes alongside the text inside them.
export function matchRects(match: Match, r?: Range): DOMRect[] {
  if (!connected(match)) return [];
  const full = r ?? range(match);
  if (match.start[0] === match.end[0]) return [...full.getClientRects()];
  if (full.collapsed) return [];
  const rects: DOMRect[] = [];
  const walker = document.createTreeWalker(
    full.commonAncestorContainer,
    NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
    { acceptNode: (n) => visibleText(n) },
  );
  walker.currentNode = match.start[0];
  const piece = document.createRange();
  for (let node: Node | null = match.start[0]; node; node = walker.nextNode()) {
    const text = node as Text;
    const last = text === match.end[0];
    if (
      !last &&
      !(
        text.compareDocumentPosition(match.end[0]) &
        Node.DOCUMENT_POSITION_FOLLOWING
      )
    )
      break;
    piece.setStart(
      text,
      text === match.start[0] ? Math.min(match.start[1], text.length) : 0,
    );
    piece.setEnd(
      text,
      last ? Math.min(match.end[1], text.length) : text.length,
    );
    for (const rect of piece.getClientRects()) rects.push(rect);
    if (last) break;
  }
  return rects;
}

const rectList = (rects: DOMRect[]): DOMRectList =>
  Object.assign(rects, { item: (n: number) => rects[n] ?? null });

const top = (i: number) => range(found.all[i]).getBoundingClientRect().top;

// below is the first match from a, before b, that's at y in the window or
// under it. They're in reading order, so only a few need measuring.
function below(a: number, b: number, y: number) {
  while (a < b) {
    const mid = (a + b) >> 1;
    if (top(mid) < y) a = mid + 1;
    else b = mid;
  }
  return a;
}

// seen is where in the window a match can be seen: clear of its top, the box
// and the message box.
function seen(view: Element) {
  const { top, bottom } = view.getBoundingClientRect();
  const composer =
    document.getElementById("composer")?.closest("form")?.offsetHeight ?? 0;
  return { top: top + 100, bottom: bottom - composer - 40 };
}

function onScreen(i: number) {
  const part = found.parts.find((p) => i >= p.first && i < p.end);
  if (!part || !connected(found.all[i])) return false;
  const { top: from, bottom } = seen(part.view);
  const y = top(i);
  return y >= from && y < bottom;
}

// closest is the first match that was on screen as the person began, or else
// the closest to it, above or below.
function closest() {
  let best = -1;
  let least = Infinity;
  for (const { view, first, end } of found.parts) {
    const moved = view.scrollTop - (found.from.get(view) ?? view.scrollTop);
    const { top: from, bottom } = seen(view);
    const i = below(first, end, from - moved);
    for (const k of [i, i - 1]) {
      if (k < first || k >= end) continue;
      const y = top(k) + moved;
      const away = y < from ? from - y : Math.max(0, y - bottom);
      if (away < least) [best, least] = [k, away];
    }
  }
  return best;
}

// paint marks the matches on screen and for a window's height around it, and
// the current one more strongly, with boxes in the match's scroller, so they
// scroll with the text and fade under the window's top and the message box as
// it does. They multiply with dark text, which stays black on yellow, and
// lighten what's under light text, in dark mode, to white on amber. (CSS
// highlights would be simpler, but WebKit doesn't reliably repaint them when
// they change.)
function paint() {
  found.painted.clear();
  for (const layer of document.querySelectorAll("[data-find-marks]"))
    layer.remove();
  const layers = new Map<Element, { box: DOMRect; layer: HTMLElement }>();
  const mark = (i: number) => {
    // Streaming Markdown can replace either endpoint before the next scan.
    const match = found.all[i];
    if (!connected(match)) return;
    const r = range(match);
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
    const rects =
      match.start[0] === match.end[0]
        ? r.getClientRects()
        : rectList(matchRects(match, r));
    for (const rect of joined(rects)) {
      const spot = document.createElement("div");
      spot.className = `absolute rounded-[3px] ${look} ${over ? "z-[2]" : ""}`;
      Object.assign(spot.style, {
        left: `${rect.left + x}px`,
        top: `${rect.top + y}px`,
        width: `${rect.width}px`,
        height: `${rect.height}px`,
      });
      layer.append(spot);
    }
  };
  for (const { view, first, end } of found.parts) {
    found.painted.set(view, view.scrollTop);
    const last = below(first, end, 2 * innerHeight);
    for (let i = below(first, end, -innerHeight); i < last; i++) mark(i);
  }
  for (const [host, { layer }] of layers) host.append(layer);
}

// joined makes one box of those side by side, as a match in colored code has
// one for each color.
export function joined(rects: DOMRectList) {
  const out: DOMRect[] = [];
  for (const r of rects) {
    if (!r.width || !r.height) continue;
    const last = out[out.length - 1];
    // A range can list a right-to-left token before the one to its left.
    if (
      last &&
      Math.abs(last.top - r.top) < 1 &&
      last.right > r.left - 1 &&
      r.right > last.left - 1
    ) {
      const left = Math.min(last.left, r.left);
      last.width = Math.max(last.right, r.right) - left;
      last.x = left;
    } else out.push(r);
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

const scrolls = (e: Element) =>
  e.scrollHeight > e.clientHeight &&
  /(auto|scroll)/.test(getComputedStyle(e).overflowY);

// The marks move when the text does: as the window or the chat column
// resizes, and as a message finishes animating in. Scrolling comes to matches
// that don't have theirs yet.
let repaint = 0;
function paintSoon() {
  if (!found.all.length || repaint) return;
  repaint = requestAnimationFrame(() => {
    repaint = 0;
    paint();
  });
}
document.addEventListener("animationend", paintSoon, true);
document.addEventListener("transitionend", paintSoon, true);
document.addEventListener(
  "scroll",
  ({ target }) => {
    const was = found.painted.get(target as Element);
    if (was === undefined) return;
    if (Math.abs((target as Element).scrollTop - was) > innerHeight / 2)
      paintSoon();
  },
  { capture: true, passive: true },
);

// reveal brings the current match on screen, if it isn't: in what scrolls
// around it, such as wide code, and then in the page. It glides to one that's
// near and goes straight to one that's far.
function reveal() {
  const m = found.all[found.index];
  const part = found.parts.find(
    (p) => found.index >= p.first && found.index < p.end,
  );
  if (!m || !part || !connected(m)) return;
  found.went = true;
  const { view } = part;
  for (
    let s = m.start[0].parentElement;
    s && s !== view && s !== document.body;
    s = s.parentElement
  ) {
    if (!/(auto|scroll)/.test(getComputedStyle(s).overflow)) continue;
    const at = range(m).getBoundingClientRect();
    const v = s.getBoundingClientRect();
    if (at.top < v.top || at.bottom > v.bottom)
      s.scrollTop += at.top - (v.top + v.height / 2);
    if (at.left < v.left || at.right > v.right)
      s.scrollLeft += at.left - (v.left + v.width / 2);
  }
  if (onScreen(found.index)) return;
  const v = view.getBoundingClientRect();
  const by = top(found.index) - (v.top + v.height / 2);
  const glide =
    Math.abs(by) < v.height * 1.5 &&
    !matchMedia("(prefers-reduced-motion: reduce)").matches;
  view.scrollBy({ top: by, behavior: glide ? "smooth" : "instant" });
}

// watch searches again as what's showing changes, such as while a reply
// streams in, and shows the new count.
function watch(show: (c: { count: number; index: number }) => void) {
  found.observer?.disconnect();
  found.resizer?.disconnect();
  if (!found.query) return;
  found.resizer = new ResizeObserver(paintSoon);
  for (const root of roots()) found.resizer.observe(root);
  found.observer = new MutationObserver((records) => {
    if (found.timer || records.every(ownMarks)) return;
    found.timer = window.setTimeout(() => {
      found.timer = 0;
      if (!found.query) return;
      const was = found.index;
      const m = found.all[was];
      scan(found.query);
      const kept = same(m);
      found.index =
        kept >= 0
          ? kept
          : was < 0
            ? closest()
            : Math.min(was, found.all.length - 1);
      paint();
      show(total());
    }, 300);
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
