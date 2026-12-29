import { XMarkIcon } from "@heroicons/react/24/outline";
import {
  Dialog,
  DialogPanel,
  DialogTitle,
  Transition,
} from "@headlessui/react";
import { useState, type ReactNode, type RefObject } from "react";

export function OverlayDialog({
  children,
  onCancel,
  initialFocus,
}: {
  children: (close: () => void) => ReactNode;
  onCancel: () => void;
  initialFocus?: RefObject<HTMLElement | null>;
}) {
  const [visible, setVisible] = useState(true);
  const close = () => setVisible(false);
  return (
    <Dialog
      open
      onClose={close}
      initialFocus={initialFocus}
      className="relative z-50"
    >
      <Transition
        appear
        show={visible}
        as="div"
        className="dialog-layer"
        afterLeave={onCancel}
        inert={!visible}
      >
        <div
          className="fixed inset-0 bg-black/25 dark:bg-black/50"
          aria-hidden="true"
        />
        {children(close)}
      </Transition>
    </Dialog>
  );
}

export function PanelDialog({
  title,
  onClose,
  initialFocus,
  actions,
  children,
}: {
  title: string;
  onClose: () => void;
  initialFocus?: RefObject<HTMLInputElement | null>;
  actions?: ReactNode;
  children: (close: () => void) => ReactNode;
}) {
  return (
    <OverlayDialog onCancel={onClose} initialFocus={initialFocus}>
      {(close) => (
        <div className="fixed inset-0 flex items-center justify-center p-5">
          <DialogPanel className="search-panel flex max-h-full w-full max-w-[440px] flex-col overflow-hidden rounded-2xl bg-white text-neutral-900 text-sm shadow-xl dark:bg-neutral-800 dark:text-white">
            <div className="flex shrink-0 items-center gap-1 px-5 pt-4 pb-3">
              <DialogTitle className="mr-auto text-base font-semibold">
                {title}
              </DialogTitle>
              {actions}
              <button
                type="button"
                className="panel-icon -mr-1 text-neutral-500 dark:text-neutral-400"
                onClick={close}
                aria-label="Close"
              >
                <XMarkIcon />
              </button>
            </div>
            <div className="min-h-0 overflow-y-auto overscroll-contain px-5 pb-5">
              {children(close)}
            </div>
          </DialogPanel>
        </div>
      )}
    </OverlayDialog>
  );
}
