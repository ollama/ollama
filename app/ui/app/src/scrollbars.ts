// Scroll bars show as a Mac's do: as the person scrolls what has more to it,
// and then they fade (data-scrolling in index.css). One that follows a reply
// by itself shows none. CSS alone can't do this, with :hover say: WebKit draws
// a bar anew only as its size, or its element's own style, changes.
const timers = new WeakMap<Element, number>();

export function showScrollBars() {
  const options = { capture: true, passive: true };
  let moved = -Infinity;
  addEventListener("wheel", () => (moved = performance.now()), options);
  addEventListener(
    "keydown",
    (e) => {
      if (!(e.target as Element).closest?.("input, textarea"))
        moved = performance.now();
    },
    options,
  );
  addEventListener(
    "scroll",
    ({ target: el }) => {
      if (!(el instanceof HTMLElement) || performance.now() - moved > 150)
        return;
      // What has nothing to scroll is still a pixel over, so that it bounces,
      // which rounds to as many as three as the page zooms.
      const over = Math.max(
        el.scrollHeight - el.clientHeight,
        el.scrollWidth - el.clientWidth,
      );
      if (over <= 3) return;
      el.dataset.scrolling = "on";
      clearTimeout(timers.get(el));
      timers.set(
        el,
        setTimeout(() => (el.dataset.scrolling = "off"), 800),
      );
    },
    options,
  );
}
