import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { menuPosition } from "@/lib/menuPosition";

export function useComposerMenu(onEscape?: () => void, alignStart = false) {
  const dropdownRef = useRef<HTMLDivElement>(null);
  const [panel, setPanel] = useState<HTMLElement | null>(null);
  const [isOpen, setIsOpen] = useState(false);

  useLayoutEffect(() => {
    const button = dropdownRef.current;
    if (!isOpen || !button || !panel) return;
    const composer = button
      .closest("[data-chat-form]")
      ?.querySelector(".composer");
    const main = button.closest("main");
    const position = () => {
      // The welcome screen scrolls and clips its children at the sidebar.
      // Measure the visible chat area, including during sidebar transitions.
      const area = main?.getBoundingClientRect();
      const width = main?.clientWidth || window.innerWidth;
      panel.style.maxWidth = Math.max(0, width - 24) + "px";
      const anchor = button.getBoundingClientRect();
      const bounds = composer?.getBoundingClientRect() ?? anchor;
      const { side, ...style } = menuPosition(
        anchor,
        bounds,
        panel.offsetWidth,
        {
          width,
          height: area?.bottom ?? window.innerHeight,
          left: area?.left,
          top: area?.top,
        },
        alignStart,
      );
      Object.assign(panel.style, style);
      panel.dataset.side = side;
    };
    const onScroll = (event: Event) => {
      if (event.target instanceof Node && !panel.contains(event.target))
        position();
    };
    position();
    // WebKit ignores focus while the unpositioned menu is still hidden.
    panel
      .querySelector<HTMLInputElement>("[data-menu-search]")
      ?.focus({ preventScroll: true });
    const observer = new ResizeObserver(position);
    observer.observe(button);
    if (main) observer.observe(main);
    if (composer) observer.observe(composer);
    window.addEventListener("resize", position);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", position);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [panel, isOpen, alignStart]);

  useEffect(() => {
    if (!isOpen) return;

    function closeOutside(event: Event) {
      if (!dropdownRef.current?.contains(event.target as Node))
        setIsOpen(false);
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.isComposing || event.defaultPrevented)
        return;
      event.preventDefault();
      setIsOpen(false);
      if (onEscape) onEscape();
      else if (!alignStart)
        dropdownRef.current
          ?.querySelector("button")
          ?.focus({ preventScroll: true });
    }

    document.addEventListener("pointerdown", closeOutside, true);
    document.addEventListener("focusin", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside, true);
      document.removeEventListener("focusin", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [isOpen, onEscape, alignStart]);

  const menuProps = {
    as: "section" as const,
    ref: setPanel,
    show: isOpen,
    inert: !isOpen,
  };
  return { dropdownRef, isOpen, setIsOpen, menuProps, panel };
}
