import { useLayoutEffect, useRef, useState } from "react";
import {
  PhotoIcon,
  MusicalNoteIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import {
  desktopFile,
  IMAGE_EXTENSIONS,
  isAudioFile,
  validateFile,
} from "@/utils/fileValidation";
import {
  AUDIO_EXTENSIONS,
  importRecording,
  isVoiceMemo,
} from "@/utils/audioImport";
import { asDataURL, type MediaKind } from "@/lib/studio";
import { MediaPreview } from "@/components/MediaPreview";
import type { ImageData } from "@/types/webview";

export function MediaInput({
  kind,
  file,
  onChange,
  onLoading,
  disabled = false,
  compact = false,
}: {
  kind: MediaKind;
  file?: ImageData;
  onChange: (file?: ImageData) => void;
  onLoading: (reading: boolean) => void;
  disabled?: boolean;
  compact?: boolean;
}) {
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const receive = useRef<typeof onChange | null>(null);
  useLayoutEffect(() => {
    receive.current = onChange;
    return () => {
      receive.current = null;
    };
  }, [onChange]);
  const extensions =
    kind === "audio"
      ? AUDIO_EXTENSIONS
      : kind === "image"
        ? IMAGE_EXTENSIONS
        : [...IMAGE_EXTENSIONS, ...AUDIO_EXTENSIONS];
  const label =
    kind === "audio"
      ? "audio recording"
      : kind === "image"
        ? "image"
        : "media file";
  const Icon = kind === "audio" ? MusicalNoteIcon : PhotoIcon;
  const accept = async (value: File) => {
    const check = validateFile(value, { allowedExtensions: extensions });
    if (!check.valid) throw new Error(check.error || "Unsupported file.");
    const prepared = await importRecording(value);
    return { filename: prepared.name, dataURL: await asDataURL(prepared) };
  };
  async function pick(value?: File) {
    if (disabled) return;
    setError("");
    try {
      if (!value && !window.webview?.selectMedia) {
        input.current?.click();
        return;
      }
      const selected = value
        ? undefined
        : await window.webview?.selectMedia?.(kind);
      if (!value && !selected) return;
      onLoading(true);
      const next = value
        ? await accept(value)
        : selected && isVoiceMemo(selected.filename)
          ? await accept(desktopFile(selected))
          : selected;
      if (next) receive.current?.(next);
    } catch (reason) {
      setError(
        reason instanceof Error ? reason.message : "Couldn’t read this file.",
      );
    } finally {
      onLoading(false);
    }
  }
  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) setDrag(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null))
          setDrag(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        setDrag(false);
        const file = event.dataTransfer.files[0];
        if (file) void pick(file);
      }}
      onPaste={(event) => {
        const file = event.clipboardData.files[0];
        if (file) {
          event.preventDefault();
          void pick(file);
        }
      }}
    >
      <input
        ref={input}
        hidden
        type="file"
        accept={extensions.map((ext) => "." + ext).join(",")}
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void pick(file);
        }}
      />
      {file ? (
        <div className="overflow-hidden rounded-xl border border-neutral-200 dark:border-white/10">
          {isAudioFile(file.filename) ? (
            <audio
              className="w-full px-3 pt-2"
              controls
              preload="metadata"
              src={file.dataURL}
              aria-label={file.filename}
            />
          ) : (
            <MediaPreview
              studio
              compact={compact}
              filename={file.filename}
              dataURL={file.dataURL}
            />
          )}
          <div className="flex items-center gap-2 pl-3 pr-1 text-[13px]">
            <span className="flex-1 truncate" title={file.filename}>
              {file.filename}
            </span>
            <button
              className="model-muted rounded-md px-2 py-1 enabled:hover:bg-neutral-500/10"
              disabled={disabled}
              onClick={() => void pick()}
            >
              Replace
            </button>
            <button
              disabled={disabled}
              className="icon-button"
              aria-label={"Remove " + file.filename}
              onClick={() => {
                setError("");
                onChange();
              }}
            >
              <XMarkIcon className="size-4" />
            </button>
          </div>
        </div>
      ) : (
        <button
          className="studio-drop"
          data-drag={drag}
          data-compact={compact}
          disabled={disabled}
          onClick={() => void pick()}
          aria-label={"Choose " + label}
        >
          <Icon className={compact ? "size-4" : "size-7 mb-1.5 model-muted"} />
          <span className="font-medium">
            {compact
              ? "Add " + label
              : "Drop a file or choose " +
                (kind === "media" ? "a " : "an ") +
                label}
          </span>
          {!compact && (
            <span className="model-muted text-xs mt-1.5">
              {kind === "image" ? "PNG, JPEG or WebP" : "WAV, M4A or MP3"} · Up
              to 10 MB
              {kind === "audio" && " · 5 min for M4A and MP3"}
            </span>
          )}
        </button>
      )}
      {error && (
        <p role="alert" className="mt-1 text-xs text-red-600 dark:text-red-400">
          {error}
        </p>
      )}
    </div>
  );
}
