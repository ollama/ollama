import { useEffect, type CSSProperties, type ReactNode, type Ref } from "react";
import { createPortal } from "react-dom";
import { Icon } from "./ui";

// Menus look like Claude's: a white panel with soft rounded corners and a
// shadow, compact rows with an icon and the label, and at the end a value,
// a key, a check, or a chevron to a submenu. They float over the window by
// what opened them (useFit places them), over a backdrop that closes them,
// as do Escape and choosing a row.

export const panel =
  "fixed max-h-[70vh] overflow-y-auto rounded-[14px] bg-page p-1 shadow-[0_10px_30px_rgba(0,0,0,0.13),0_2px_6px_rgba(0,0,0,0.06)] ring-1 ring-black/[0.04]";

// Layer is a menu's backdrop and what's on it. It goes at the end of the
// page, so the menu floats over the window wherever what opened it is: in
// the rail, its glass would otherwise hold the menu inside it, as anything
// with a backdrop filter holds what's fixed in it.
export function Layer({
  onClose,
  children,
}: {
  onClose(): void;
  children: ReactNode;
}) {
  useEffect(() => {
    const esc = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      onClose();
    };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);
  return createPortal(
    <div data-layer className="fixed inset-0 z-[60]">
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

// Panel is a menu's panel, placed by the element whose anchor name it
// gives.
export function Panel({
  ref,
  anchor,
  className = "",
  children,
}: {
  ref: Ref<HTMLDivElement>;
  anchor: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div
      ref={ref}
      role="menu"
      className={`${panel} ${className}`}
      style={{ positionAnchor: anchor } as CSSProperties}
    >
      {children}
    </div>
  );
}

export function Rule() {
  return <div className="mx-2.5 my-1 h-px bg-line" />;
}

// Label is a quiet heading over some rows.
export function Label({ children }: { children: ReactNode }) {
  return (
    <div className="px-2.5 pt-1.5 pb-0.5 text-[12.5px] text-muted">
      {children}
    </div>
  );
}

// Row is one row of a menu. A row with a submenu is open while its
// submenu shows, and anchors it.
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
  anchor,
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
  // anchor names the row while it's open, for its submenu.
  anchor?: string;
  danger?: boolean;
  href?: string;
  onHover?: () => void;
  onClick?: () => void;
  // children go at the end, such as a switch.
  children?: ReactNode;
}) {
  const look = `flex w-full items-center gap-2.5 rounded-[9px] px-2.5 py-[5px] text-left text-[14px] leading-5 whitespace-nowrap ${danger ? "text-red" : "text-ink"} ${onClick || href ? "hover:bg-hover" : ""} ${open ? "bg-hover" : ""}`;
  const inner = (
    <>
      {icon && (
        <span className="grid w-4 shrink-0 place-items-center text-text2">
          <Icon name={icon} size={14} />
        </span>
      )}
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
        {checked ? (
          <Icon name="checkmark" size={12} weight="medium" />
        ) : (
          hotkey && <span>{hotkey}</span>
        )}
        {more && <Icon name="chevron.right" size={11} weight="semibold" />}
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
      style={open && anchor ? ({ anchorName: anchor } as CSSProperties) : {}}
    >
      {inner}
    </button>
  );
}

// Tag is a small grey pill after a row's label, such as Cloud.
export function Tag({
  blue,
  children,
}: {
  blue?: boolean;
  children: ReactNode;
}) {
  return (
    <span
      className={`rounded-md px-1.5 py-px text-[12px] ${blue ? "bg-blue-bg text-blue" : "bg-hover text-muted"}`}
    >
      {children}
    </span>
  );
}
