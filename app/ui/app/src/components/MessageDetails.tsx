import { Transition } from "@headlessui/react";
import { ChevronRightIcon } from "@heroicons/react/24/outline";
import { useId, useState, type PropsWithChildren, type ReactNode } from "react";

export function MessageDetails({
  label,
  children,
}: PropsWithChildren<{ label: ReactNode }>) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <div className="message-details min-w-0 text-[13px] text-neutral-600 dark:text-neutral-400">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
        className="flex max-w-full items-center gap-1.5 rounded py-0.5 text-left hover:text-neutral-950 dark:hover:text-neutral-100"
      >
        <ChevronRightIcon className="size-3.5 shrink-0 stroke-2" />
        <span className="min-w-0 [overflow-wrap:anywhere]">{label}</span>
      </button>
      <Transition
        show={open}
        as="div"
        id={id}
        inert={!open}
        className="message-detail-panel grid"
      >
        <div className="min-h-0 overflow-hidden">
          <div className="ml-1.5 mt-1 max-h-72 overflow-auto border-l-2 border-neutral-200 pl-3 text-xs select-text dark:border-white/10">
            {children}
          </div>
        </div>
      </Transition>
    </div>
  );
}
