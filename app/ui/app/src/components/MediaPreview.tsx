import { useEffect, useState } from "react";
import { DialogPanel, DialogTitle } from "@headlessui/react";
import {
  PhotoIcon,
  SpeakerWaveIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import { mediaType } from "@/utils/imageUtils";
import { OverlayDialog } from "./ui/OverlayDialog";

type FileData = Uint8Array | number[] | string;
type MediaPreviewProps = {
  filename: string;
  data?: FileData;
  dataURL?: string;
  compact?: boolean;
  studio?: boolean;
};

// The native picker provides a data URL, past messages contain base64 and
// dropped files are byte arrays. Keep object URLs stable as the user types.
function useFileSource(type?: string, data?: FileData, dataURL?: string) {
  const [url, setURL] = useState("");
  useEffect(() => {
    if (!type || dataURL || typeof data === "string" || !data?.length) {
      setURL("");
      return;
    }
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const link = URL.createObjectURL(new Blob([bytes], { type }));
    setURL(link);
    return () => URL.revokeObjectURL(link);
  }, [type, data, dataURL]);
  if (!type) return "";
  if (dataURL) return dataURL;
  if (typeof data === "string")
    return data ? `data:${type};base64,${data}` : "";
  return data?.length ? url : "";
}

export function MediaPreview({
  filename,
  data,
  dataURL,
  compact,
  studio,
}: MediaPreviewProps) {
  const [open, setOpen] = useState(false);
  const [zoom, setZoom] = useState(false);
  const [failedSource, setFailedSource] = useState<string>();
  const type = mediaType(filename);
  const audio = type === "audio/wav";
  const source = useFileSource(
    type,
    audio && !open ? undefined : data,
    dataURL,
  );
  const failed = !!source && failedSource === source;
  const available = !!(data?.length || dataURL) && !failed;
  const label = available
    ? "Preview " + filename
    : "Preview unavailable for " + filename;
  const sizes = studio
    ? compact
      ? "max-h-28"
      : "max-h-[min(26vh,15rem)]"
    : compact
      ? "size-8"
      : "size-20";
  return (
    <>
      <button
        type="button"
        className={`media-trigger ${studio ? "block w-full" : "inline-flex shrink-0 rounded-lg"} ${audio && !compact ? "gap-2 px-3 py-2 bg-neutral-500/10 max-w-56" : ""}`}
        onClick={() => setOpen(true)}
        disabled={!available}
        title={label}
        aria-label={label}
        aria-haspopup="dialog"
      >
        {audio ? (
          <>
            <SpeakerWaveIcon className="size-5 shrink-0" />
            {!compact && <span className="truncate text-sm">{filename}</span>}
          </>
        ) : source && !failed ? (
          <img
            alt={filename}
            src={source}
            className={`media-image ${sizes} ${studio ? "mx-auto object-contain" : "rounded-lg object-cover"}`}
            decoding="async"
            loading={studio ? "eager" : "lazy"}
            onError={() => setFailedSource(source)}
          />
        ) : (
          <span
            className={`flex items-center justify-center gap-2 text-sm text-neutral-500 dark:text-neutral-400 ${studio ? "min-h-24" : sizes}`}
          >
            <PhotoIcon className="size-5" />
            {studio && failed && "Couldn’t load this image."}
          </span>
        )}
      </button>
      {open && (
        <OverlayDialog
          onCancel={() => {
            setOpen(false);
            setZoom(false);
          }}
        >
          {(close) => (
            <div className="fixed inset-0 flex items-center justify-center px-6">
              <DialogPanel
                className={`search-panel flex max-h-[88vh] min-w-0 flex-col overflow-hidden rounded-2xl bg-white text-neutral-900 shadow-xl dark:bg-neutral-800 dark:text-white ${audio ? "w-full max-w-md" : "max-w-full min-w-[min(20rem,85vw)]"}`}
              >
                <header className="flex items-center gap-4 py-2 pl-4 pr-2">
                  <DialogTitle
                    className="min-w-0 flex-1 truncate text-sm font-medium"
                    title={filename}
                  >
                    {filename}
                  </DialogTitle>
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="Close preview"
                    onClick={close}
                  >
                    <XMarkIcon className="size-4" />
                  </button>
                </header>
                {failed ? (
                  <p role="alert" className="px-4 pb-4 text-sm">
                    This file could not be played or displayed.
                  </p>
                ) : audio ? (
                  source && (
                    <audio
                      src={source}
                      aria-label={filename}
                      className="w-full px-3 pb-3"
                      controls
                      preload="metadata"
                      onError={() => setFailedSource(source)}
                    />
                  )
                ) : (
                  <div className="mx-3 mb-3 overflow-auto overscroll-contain rounded-lg">
                    <button
                      type="button"
                      className="block mx-auto"
                      onClick={() => setZoom(!zoom)}
                      aria-label={zoom ? "Fit image" : "Zoom in"}
                      title={zoom ? "Fit image" : "Zoom in"}
                    >
                      <img
                        src={source}
                        alt={filename}
                        className={`media-image ${zoom ? "max-w-none min-w-[min(34rem,80vw)] cursor-zoom-out" : "max-h-[75vh] max-w-[calc(100vw-4.5rem)] object-contain cursor-zoom-in"}`}
                      />
                    </button>
                  </div>
                )}
              </DialogPanel>
            </div>
          )}
        </OverlayDialog>
      )}
    </>
  );
}
