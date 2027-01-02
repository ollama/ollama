import { useLayoutEffect, useRef, type RefObject } from "react";

// Motion shows where things go: a message leaves the box for the chat, and
// what's in the middle makes room for what opens beside it. Nothing moves that
// isn't going somewhere, and with Reduce Motion on, nothing does.

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
export const still = () => reduced.matches || document.hidden;

// curve is one of index.css's springs, and ease what animate takes for it: the
// web view of macOS before 14.2 doesn't know linear(), and animate would throw.
const curve = (name: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(`--ease-${name}`);
const linear = CSS.supports("transition-timing-function", "linear(0, 1)");
export const ease = (name: string) => (linear ? curve(name) : "ease-out");

// spring has el go from how it was to how it is, on one of those: at says how
// it looks with how much is left, from 1 to 0. Each step is a keyframe, as
// WebKit draws what's eased by linear() itself, at 60 frames a second, and
// leaves the rest to the display, at up to 120. That takes a layer each, so a
// list's rows are quicker left to WebKit.
function spring(
  el: HTMLElement,
  name: string,
  duration: number,
  at: (left: number) => Keyframe,
) {
  // It holds still for a moment first, as it has already begun by the time the
  // display has it, and would start with a jump.
  const wait = 32;
  const steps = curve(name).match(/[\d.]+/g)!;
  const frames = steps.map((step) => at(1 - Number(step)));
  frames[0].offset = wait / (wait + duration);
  return el.animate([at(1), ...frames], wait + duration);
}

const fromY = (by: number) => (left: number) => ({
  transform: `translateY(${by * left}px)`,
});

// useSlide has el slide up or down from where it was as its place changes. It
// goes from wherever it's got to, and is just there after another page. It's
// moved by translate, as aside moves it by transform.
export function useSlide(el: RefObject<HTMLElement | null>, place: unknown) {
  const s = useRef<{ place: unknown; foot?: number; run?: Animation }>({
    place,
  }).current;
  if (s.place !== place) {
    const at = el.current?.getBoundingClientRect();
    s.place = place;
    s.foot = at?.height ? at.bottom : undefined;
  }
  useLayoutEffect(() => {
    const { foot } = s;
    s.foot = undefined;
    if (foot === undefined || still()) return;
    s.run?.cancel();
    const by = foot - el.current!.getBoundingClientRect().bottom;
    s.run = spring(el.current!, "card", 300, (left) => ({
      translate: `0 ${by * left}px`,
    }));
  }, [place]);
}

// lift has a message rise out of the message box to its place, with what's
// above it moving up to make room. moved is how far that already went.
export function lift(thread: HTMLElement, message: HTMLElement, moved: number) {
  const box = document.querySelector("[data-pill]")?.getBoundingClientRect();
  if (still() || !box) return;
  // Coming back from far up, it's just there.
  const up = moved > 0 && moved < 600 ? moved : 0;
  if (up) spring(thread, "pane", 440, fromY(up));
  const rest = box.top + 8 - message.getBoundingClientRect().top;
  if (rest > 0) spring(message, "pane", 440, fromY(rest));
}

// changed is where a message was on screen as it was sent again, changed, and
// when, until it's there anew.
export const changed = { at: Infinity, top: 0 };
let gliding: { run?: Animation; since: number } | null = null;

// glide takes the chat from there to where the message ends up, as what came
// after it goes. Where that is settles over the next few frames, as the reply
// begins, so until then each change aims it again.
export function glide(thread: HTMLElement, message: HTMLElement) {
  gliding ??= { since: performance.now() };
  if (performance.now() - gliding.since > 60) {
    changed.at = Infinity;
    gliding = null;
    return;
  }
  const sofar = gliding.run?.currentTime ?? 0;
  gliding.run?.cancel();
  const by = changed.top - message.getBoundingClientRect().top;
  if (still() || !by) return;
  gliding.run = spring(thread, "pane", 320, fromY(by));
  gliding.run.currentTime = sofar;
}

// held is the first line of a reply in view, and where, as thinking is about to
// show or hide, which mustn't move what's being read.
export const held: { line?: HTMLElement; top: number } = { top: 0 };
export function hold() {
  const lines = document.querySelectorAll<HTMLElement>("[data-thread] .md > *");
  held.line = [...lines].find((e) => e.getBoundingClientRect().bottom > 64);
  held.top = held.line?.getBoundingClientRect().top ?? 0;
}

// aside slides what's in the middle of the window over from where it was, as
// something opens or closes beside it, along with what goes where the sidebar
// ends (data-edge). fit makes the room, and says how far the middle moved.
export function aside(root: HTMLElement, fit: () => number) {
  const all = (what: string) => [...root.querySelectorAll<HTMLElement>(what)];
  const edges = all("[data-edge]").map((el) => ({ el, was: el.offsetLeft }));
  const middle = fit();
  if (still()) return;
  const slide = (el: HTMLElement, by: number) => {
    if (!by) return;
    // One that's still on its way goes on from there.
    const from = by + new DOMMatrix(getComputedStyle(el).transform).m41;
    spring(el, "pane", 320, (left) => ({
      transform: `translateX(${from * left}px)`,
    }));
  };
  for (const { el, was } of edges) slide(el, was - el.offsetLeft);
  for (const el of all("[data-beside]")) slide(el, middle);
}

// useGlide has the rows of a list that stay, as others go, slide to where they
// are now.
export function useGlide(list: RefObject<HTMLElement | null>) {
  const tops = useRef(new Map<string, number>());
  useLayoutEffect(() => {
    const was = tops.current;
    tops.current = new Map();
    for (const row of list.current!.querySelectorAll<HTMLElement>(
      "[data-row]",
    )) {
      const id = row.dataset.row!;
      tops.current.set(id, row.offsetTop);
      const by = (was.get(id) ?? row.offsetTop) - row.offsetTop;
      if (still() || !by) continue;
      row.animate(
        [{ transform: `translateY(${by}px)` }, { transform: "none" }],
        { duration: 180, easing: ease("pane") },
      );
    }
  });
}

// lowest is how far a chat scrolls. What's still moving to its place in it can
// reach lower, which doesn't count.
export const lowest = (el: HTMLElement, all: HTMLElement) =>
  Math.max(0, all.offsetHeight - el.clientHeight);

// glideDown takes a chat to its bottom as a reply comes in, however far that
// moves on the way, until they scroll away. If they get there first, it leaves
// them to it: setting where it's scrolled would stop the bounce.
export function glideDown(
  el: HTMLElement,
  all: HTMLElement,
  f: { on: boolean; top: number; frame: number },
): number {
  const { k, c } = pull(0.3, 1);
  let [y, v, last] = [el.scrollTop, 0, performance.now()];
  const step = (now: number) => {
    const bottom = lowest(el, all);
    if (el.scrollTop >= bottom) {
      f.top = el.scrollTop;
      f.frame = 0;
      return;
    }
    y = Math.max(y, el.scrollTop);
    const dt = Math.min(0.05, (now - last) / 1000) / 4;
    last = now;
    for (let i = 0; i < 4; i++) {
      v += (k * (bottom - y) - c * v) * dt;
      y += v * dt;
    }
    if (bottom - y < 0.5) y = bottom;
    if (f.on) {
      el.scrollTop = y;
      f.top = el.scrollTop;
    }
    f.frame = f.on && y < bottom ? requestAnimationFrame(step) : 0;
  };
  return requestAnimationFrame(step);
}

const pull = (response: number, damping: number) => ({
  k: ((2 * Math.PI) / response) ** 2,
  c: (4 * Math.PI * damping) / response,
});

// useStretch moves a highlight to what's selected. Its top and bottom each
// run on a spring of their own: the edge in front goes quickly and the one
// behind follows, so it stretches as it goes and settles with a little give.
// With Reduce Motion on, it moves at once.
export function useStretch(
  box: RefObject<HTMLElement | null>,
  selected: () => HTMLElement | null | undefined,
) {
  const at = useRef({ edges: [edge(), edge()], frame: 0, shown: false });
  useLayoutEffect(() => {
    const el = box.current;
    const to = selected();
    if (!el) return;
    const s = at.current;
    el.style.opacity = to ? "1" : "0";
    if (!to) {
      s.shown = false;
      return;
    }
    const [top, bottom] = s.edges;
    const down = to.offsetTop > top.to;
    Object.assign(top, down ? behind : front, { to: to.offsetTop });
    Object.assign(bottom, down ? front : behind, {
      to: to.offsetTop + to.offsetHeight,
    });
    if (!s.shown || reduced.matches) {
      for (const e of s.edges) Object.assign(e, { x: e.to, v: 0 });
      s.shown = true;
    }
    const draw = () => {
      el.style.transform = `translateY(${top.x}px)`;
      el.style.height = Math.max(0, bottom.x - top.x) + "px";
    };
    draw();
    if (s.frame || s.edges.every((e) => e.x === e.to)) return;
    let last = performance.now();
    const step = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000) / 4;
      last = now;
      for (const e of s.edges) {
        for (let i = 0; i < 4; i++) {
          e.v += (-e.k * (e.x - e.to) - e.c * e.v) * dt;
          e.x += e.v * dt;
        }
        if (Math.abs(e.x - e.to) < 0.1 && Math.abs(e.v) < 1) {
          e.x = e.to;
          e.v = 0;
        }
      }
      draw();
      const done = s.edges.every((e) => e.x === e.to);
      s.frame = done ? 0 : requestAnimationFrame(step);
    };
    s.frame = requestAnimationFrame(step);
  });
}

const edge = () => ({ x: 0, v: 0, to: 0, k: 0, c: 0 });
const front = pull(0.22, 0.8);
const behind = pull(0.3, 0.86);
