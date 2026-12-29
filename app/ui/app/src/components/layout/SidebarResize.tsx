import { useEffect, useRef, useState, type PointerEvent } from "react";
import { defaultHistory, sidebarWidth } from "@/lib/historyView";

type Drag = {
  shell: HTMLElement;
  id: number;
  start: number;
  width: number;
  next: number;
};

export function SidebarResize({
  width,
  onChange,
}: {
  width: number;
  onChange: (width: number) => void;
}) {
  const drag = useRef<Drag | null>(null);
  const [viewport, setViewport] = useState(() => window.innerWidth);
  const size = sidebarWidth(width, viewport);
  const max = sidebarWidth(480, viewport);
  useEffect(() => {
    const resize = () => setViewport(window.innerWidth);
    window.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("resize", resize);
      const shell = drag.current?.shell;
      if (shell) {
        shell.style.removeProperty("--drag-width");
        delete shell.dataset.resizing;
      }
    };
  }, []);

  const update = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    const next = sidebarWidth(d.width + e.clientX - d.start, window.innerWidth);
    if (next === d.next) return;
    d.next = next;
    d.shell.style.setProperty("--drag-width", next + "px");
    e.currentTarget.setAttribute("aria-valuenow", String(next));
  };
  const finish = (e: PointerEvent<HTMLDivElement>, commit = false) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    if (commit) update(e);
    drag.current = null;
    d.shell.style.removeProperty("--drag-width");
    delete d.shell.dataset.resizing;
    if (commit && d.next !== d.width) onChange(d.next);
    else e.currentTarget.setAttribute("aria-valuenow", String(size));
  };

  return (
    <div
      className="sidebar-resize"
      role="separator"
      tabIndex={0}
      aria-label="Resize sidebar"
      aria-orientation="vertical"
      aria-controls="chat-sidebar"
      aria-valuemin={220}
      aria-valuemax={max}
      aria-valuenow={size}
      title="Drag to resize. Double-click to reset."
      onDoubleClick={() => onChange(defaultHistory.width)}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 32 : 8;
        const changes: Record<string, number> = {
          ArrowLeft: size - step,
          ArrowRight: size + step,
          Home: 220,
          End: max,
          Enter: defaultHistory.width,
        };
        if (!(e.key in changes)) return;
        e.preventDefault();
        onChange(sidebarWidth(changes[e.key], viewport));
      }}
      onPointerDown={(e) => {
        if (e.button !== 0 || !e.isPrimary || drag.current) return;
        const shell = e.currentTarget.closest<HTMLElement>(".desktop-shell");
        if (!shell) return;
        // Stop WebKit from extending a selection into the transcript during a drag.
        e.preventDefault();
        e.currentTarget.focus({ preventScroll: true });
        e.currentTarget.setPointerCapture(e.pointerId);
        shell.dataset.resizing = "";
        drag.current = {
          id: e.pointerId,
          start: e.clientX,
          width: size,
          next: size,
          shell,
        };
      }}
      onPointerMove={update}
      onPointerUp={(e) => finish(e, true)}
      onPointerCancel={(e) => finish(e)}
      onLostPointerCapture={(e) => finish(e)}
    />
  );
}
