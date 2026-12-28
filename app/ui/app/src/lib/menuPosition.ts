type Bounds = Pick<DOMRect, "left" | "right" | "top" | "bottom">;

export function menuPosition(
  anchor: Bounds,
  bounds: Bounds,
  panelWidth: number,
  viewport: { width: number; height: number; left?: number; top?: number },
  alignStart = false,
) {
  const gap = 8;
  let top = Math.min(bounds.top, anchor.top);
  const bottom = Math.max(bounds.bottom, anchor.bottom);
  const leftEdge = viewport.left ?? 0;
  const rightEdge = leftEdge + viewport.width;
  const topEdge = (viewport.top ?? 52) + 12 + gap;
  const below = viewport.height - bottom - 12 - gap;
  // A tall draft can leave almost no space on either side. Anchor to its
  // controls so the menu is still usable in a shallow window.
  if (
    anchor.top > top &&
    anchor.bottom <= bounds.bottom &&
    Math.max(top - topEdge, below) < 210
  )
    top = anchor.top;
  const above = top - topEdge;
  // A folder button sits outside the editor. Open away from the editor if
  // there is room for the folder name, a few entries and the change action.
  const up =
    anchor.top >= bounds.bottom
      ? below < Math.min(192, above)
      : above >= Math.min(310, below);
  const preferred = alignStart
    ? bounds.left
    : anchor.left + anchor.right > leftEdge + rightEdge
      ? anchor.right - panelWidth
      : anchor.left;
  const left = Math.max(
    leftEdge + 12,
    Math.min(preferred, rightEdge - panelWidth - 12),
  );
  return {
    side: up ? "top" : "bottom",
    left: Math.round(left - anchor.left) + "px",
    top: up ? "auto" : Math.round(bottom - anchor.top + gap) + "px",
    bottom: up ? Math.round(anchor.bottom - top + gap) + "px" : "auto",
    maxHeight: Math.max(0, Math.min(372, up ? above : below)) + "px",
  };
}
