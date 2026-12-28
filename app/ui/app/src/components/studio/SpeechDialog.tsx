import { useState } from "react";
import { DialogPanel, DialogTitle } from "@headlessui/react";
import { XMarkIcon } from "@heroicons/react/24/outline";
import type { Model } from "@/gotypes";
import { OverlayDialog } from "@/components/ui/OverlayDialog";
import { StudioTool } from "./StudioTool";
import { newStudioDraft } from "@/lib/studio";

export default function SpeechDialog({
  text,
  models,
  onClose,
}: {
  text: string;
  models: Model[];
  onClose: () => void;
}) {
  const [selected, setSelected] = useState(models[0]?.model);
  const [draft, setDraft] = useState(() => newStudioDraft("speech", text));
  const model = models.find((m) => m.model === selected) ?? models[0];
  return (
    <OverlayDialog onCancel={onClose}>
      {(close) => (
        <div className="fixed inset-0 grid place-items-center px-5">
          <DialogPanel className="search-panel w-full max-w-[34rem] rounded-2xl bg-white text-neutral-900 shadow-xl dark:bg-neutral-800 dark:text-white">
            <header className="flex items-center justify-between pl-5 pr-3 py-3">
              <DialogTitle className="font-semibold">
                Text to speech
              </DialogTitle>
              <button
                type="button"
                className="icon-button"
                aria-label="Close speech"
                onClick={close}
              >
                <XMarkIcon className="size-4" />
              </button>
            </header>
            <div className="max-h-[min(74vh,calc(100vh-7rem))] overflow-auto overscroll-contain px-5 text-sm">
              {model ? (
                <StudioTool
                  task="speech"
                  model={model}
                  choices={models}
                  onSelect={setSelected}
                  draft={draft}
                  onChange={setDraft}
                />
              ) : (
                <p className="pb-5 model-muted">
                  This speech model is no longer installed.
                </p>
              )}
            </div>
          </DialogPanel>
        </div>
      )}
    </OverlayDialog>
  );
}
