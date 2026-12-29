import { OverlayDialog } from "./OverlayDialog";
import { DialogPanel, DialogTitle } from "@headlessui/react";
import type { PropsWithChildren, ReactNode } from "react";

export function Confirmation({
  title,
  children,
  accept,
  onCancel,
  onConfirm,
  destructive,
}: PropsWithChildren<{
  title: ReactNode;
  accept: string;
  onCancel: () => void;
  onConfirm: () => void;
  destructive?: boolean;
}>) {
  return (
    <OverlayDialog onCancel={onCancel}>
      {(close) => (
        <div className="fixed inset-0 flex items-center justify-center p-5">
          <DialogPanel className="search-panel max-h-full w-full max-w-[400px] overflow-y-auto rounded-2xl bg-white text-neutral-900 p-5 shadow-xl dark:bg-neutral-800 dark:text-white">
            <DialogTitle className="flex items-center gap-2 font-semibold text-base">
              {title}
            </DialogTitle>
            {children}
            <div className="mt-5 flex justify-end gap-2 text-sm font-medium">
              <button
                type="button"
                data-autofocus
                className="rounded-lg px-3 py-2 hover:bg-neutral-500/10"
                onClick={close}
              >
                Cancel
              </button>
              <button
                type="button"
                className={`rounded-lg px-3 py-2 text-white ${destructive ? "bg-red-600 hover:bg-red-700" : "bg-blue-600 hover:bg-blue-700"}`}
                onClick={onConfirm}
              >
                {accept}
              </button>
            </div>
          </DialogPanel>
        </div>
      )}
    </OverlayDialog>
  );
}
