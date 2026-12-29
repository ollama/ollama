import { useEffect, useRef, type ReactNode, type Ref } from "react";
import { createPortal } from "react-dom";
import { Drawn } from "./icons";
import { Icon } from "./ui";

// Menus are a white panel with soft rounded corners and a
// shadow, compact rows with an icon and the label, and at the end a value,
// a key, a check, or a chevron to a submenu. They float over the window by
// what opened them (usePlace puts them there), over a backdrop that closes them,
// as do Escape, a hotkey for something else and choosing a row. The up and down
// arrows go through the rows. They open from what opened them, quickly,
// and don't move once open. One that scrolls has no scroll bar, which would
// push its rows over.

export const panel =
  "fixed max-h-[70vh] overflow-y-auto [&::-webkit-scrollbar]:w-0 rounded-[14px] bg-page p-1 shadow-[0_10px_30px_rgba(0,0,0,0.13),0_2px_6px_rgba(0,0,0,0.06)] ring-1 ring-black/[0.04] dark:bg-card dark:ring-white/10";

// Layer is a menu's backdrop and what's on it. It goes at the end of the
// page, so the menu floats over the window wherever what opened it is: the
// list would otherwise cut it off at its edge.
export function Layer({
  onClose,
  children,
}: {
  onClose(): void;
  children: ReactNode;
}) {
  const layer = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      // The window has done what a hotkey does by now (useWindowKeys).
      const hotkey = e.defaultPrevented && (e.metaKey || e.ctrlKey);
      if (e.key !== "Escape" && !hotkey) return;
      e.preventDefault();
      onClose();
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [onClose]);
  useEffect(() => {
    const was = document.activeElement as HTMLElement | null;
    const arrows = (e: KeyboardEvent) => {
      const by = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (!by || e.metaKey || e.ctrlKey || e.altKey) return;
      // A search in a menu goes through what it found by itself.
      const at = document.activeElement;
      if (layer.current!.contains(at) && at?.matches("input, textarea")) return;
      const menu = [...layer.current!.querySelectorAll("[role=menu]")].pop();
      const rows = [
        ...(menu?.querySelectorAll<HTMLElement>(
          "[role=menuitem]:not([disabled])",
        ) ?? []),
      ];
      if (!rows.length) return;
      e.preventDefault();
      e.stopPropagation();
      const i = rows.indexOf(at as HTMLElement);
      const next = i < 0 ? (by > 0 ? 0 : -1) : (i + by) % rows.length;
      rows.at(next)!.focus();
    };
    window.addEventListener("keydown", arrows, true);
    return () => {
      window.removeEventListener("keydown", arrows, true);
      // The cursor goes back where it was, unless it's somewhere new.
      if (document.activeElement === document.body)
        was?.focus({ preventScroll: true });
    };
  }, []);
  return createPortal(
    <div ref={layer} data-layer className="fixed inset-0 z-[60]">
      <div
        className="absolute inset-0"
        onClick={onClose}
        onContextMenu={(e) => {
          // A right-click away from the menu closes it and goes on to what's
          // under the pointer, as the Mac's own menus do.
          e.preventDefault();
          const { clientX, clientY } = e;
          onClose();
          requestAnimationFrame(() =>
            document.elementFromPoint(clientX, clientY)?.dispatchEvent(
              new MouseEvent("contextmenu", {
                bubbles: true,
                cancelable: true,
                clientX,
                clientY,
              }),
            ),
          );
        }}
      />
      {children}
    </div>,
    document.body,
  );
}

// Panel is a menu's panel, which usePlace places.
export function Panel({
  ref,
  className = "",
  children,
}: {
  ref: Ref<HTMLDivElement>;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div ref={ref} role="menu" className={`${panel} animate-menu ${className}`}>
      {children}
    </div>
  );
}

// keepInView scrolls a list just enough for one of its rows to show, and
// nothing around the list, or sideways.
export function keepInView(list: HTMLElement | null, i: number) {
  const row = list?.children[i] as HTMLElement | undefined;
  if (!list || !row) return;
  const gap = 4;
  const top = row.offsetTop - gap;
  const bottom = row.offsetTop + row.offsetHeight + gap - list.clientHeight;
  list.scrollTop = Math.min(top, Math.max(bottom, list.scrollTop));
}

export function Rule() {
  return <div className="mx-2.5 my-1 h-px shrink-0 bg-line" />;
}

// mark is the end of a row, as wide for a number as for a check or an arrow, so
// they line up down the menu.
const mark = "inline-flex min-w-3.5 items-center justify-center";

// Row is one row of a menu. A row with a submenu is open while its submenu
// shows, by it. In a menu the keyboard goes through too, one row at a time is
// selected, rather than the one under the pointer.
export function Row({
  icon,
  label,
  note,
  tag,
  value,
  hotkey,
  checked,
  more,
  open,
  selected,
  danger,
  href,
  onHover,
  onClick,
  children,
}: {
  icon?: string;
  label: ReactNode;
  note?: string;
  tag?: ReactNode;
  value?: string;
  hotkey?: string;
  checked?: boolean;
  more?: boolean;
  open?: boolean;
  selected?: boolean;
  danger?: boolean;
  href?: string;
  onHover?: () => void;
  onClick?: () => void;
  // children go at the end, such as a switch.
  children?: ReactNode;
}) {
  const look = `flex w-full items-center gap-2.5 rounded-[10px] py-1 pr-2.5 ${icon ? "pl-2" : "pl-2.5"} text-left text-[14px] leading-5 whitespace-nowrap !outline-none focus-visible:bg-hover dark:focus-visible:bg-active ${danger ? "text-red" : "text-ink"} ${(onClick || href) && selected === undefined ? "hover:bg-hover dark:hover:bg-active" : ""} ${open || selected ? "bg-hover dark:bg-active" : ""}`;
  const inner = (
    <>
      {icon && <Drawn name={icon} />}
      <span className="flex min-w-0 flex-col gap-px">
        <span className="flex items-center gap-2">
          <span className="truncate">{label}</span>
          {tag}
        </span>
        {note && (
          <span className="text-[12px] whitespace-normal text-muted">
            {note}
          </span>
        )}
      </span>
      <span
        className={`ml-auto inline-flex items-center gap-2 pl-5 text-[13.5px] ${checked ? "text-accent" : "text-subtle"}`}
      >
        {value && <span className="text-muted">{value}</span>}
        {(checked || hotkey) && (
          <span className={mark}>
            {checked ? (
              <Icon name="checkmark" size={12} weight="medium" />
            ) : (
              hotkey
            )}
          </span>
        )}
        {more && (
          <span className={mark}>
            <Icon name="chevron.right" size={11} weight="semibold" />
          </span>
        )}
        {children}
      </span>
    </>
  );
  if (href) {
    return (
      <a
        href={href}
        target="_blank"
        rel="noreferrer"
        role="menuitem"
        onMouseEnter={onHover}
        onClick={onClick}
        className={look}
      >
        {inner}
      </a>
    );
  }
  return (
    <button
      type="button"
      role="menuitem"
      onClick={onClick}
      onMouseEnter={onHover}
      data-open={open || undefined}
      disabled={!onClick}
      className={`${look} disabled:opacity-100`}
    >
      {inner}
    </button>
  );
}
