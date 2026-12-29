import { call } from "./bridge";

// How big the page is, as ⌘+, ⌘- and ⌘0 make it (Ctrl on Windows): the
// window zooms the page as Safari does, so everything grows together and
// icons are drawn again for it (see icons.tsx). The page keeps the size,
// and sets it as it starts. --zoom is it, for what must stay beside the
// window's own buttons as the page grows.
//
// The page grows one step at most: bigger, its layout runs out of room.
const steps = [0.75, 0.85, 1, 1.1];
const key = "zoom";
let zoom = Math.min(
  Math.max(Number(localStorage.getItem(key)) || 1, steps[0]),
  steps[steps.length - 1],
);

function set(next: number) {
  zoom = next;
  document.documentElement.style.setProperty("--zoom", String(zoom));
  localStorage.setItem(key, String(zoom));
  call("window.scale", { factor: zoom }).catch(() => {});
}

set(zoom);

// zoomBy makes the page a step bigger (1), a step smaller (-1), or its
// usual size (0).
export function zoomBy(by: -1 | 0 | 1) {
  if (by === 0) return set(1);
  const next =
    by > 0
      ? steps.find((s) => s > zoom + 0.001)
      : steps.findLast((s) => s < zoom - 0.001);
  if (next) set(next);
}

// zoomed is how big the page is.
export const zoomed = () => zoom;
