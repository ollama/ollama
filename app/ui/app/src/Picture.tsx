import { useState } from "react";
import { call } from "./bridge";
import { Layer } from "./Menu";
import type { Outgoing } from "./types";

// From is where Go finds a picture whole: the nth file a message came with.
type From = { id: string; block: string; n: number };

// whole is a picture all of its size, once it's ready to draw, or its small
// copy if it's gone from where it was.
async function whole(file: Outgoing, from?: From): Promise<string> {
  const small = file.thumb!;
  try {
    const src = file.data
      ? `data:image/png;base64,${file.data}`
      : await call<string>("files.picture", from ?? { path: file.path });
    if (!src) return small;
    const img = new Image();
    img.src = src;
    await img.decode();
    return src;
  } catch {
    return small;
  }
}

// Picture is a picture in a message, which a click opens as large as the window
// has room for. A click anywhere, or Escape, closes it.
export function Picture({
  file,
  from,
  className,
}: {
  file: Outgoing;
  from?: From;
  className: string;
}) {
  const [open, setOpen] = useState("");
  return (
    <>
      <button
        type="button"
        title={file.name}
        aria-label={`Open ${file.name}`}
        onClick={async () => setOpen(await whole(file, from))}
      >
        <img
          src={file.thumb}
          alt={file.name}
          className={`block border border-line object-cover ${className}`}
        />
      </button>
      {open && (
        <Layer onClose={() => setOpen("")}>
          <div
            role="dialog"
            aria-label={file.name}
            // The second click of two on the picture isn't to close it.
            onClick={(e) => e.detail < 2 && setOpen("")}
            className="absolute inset-0 grid animate-fade place-items-center bg-black/75"
          >
            <img
              src={open}
              alt={file.name}
              className="max-h-[calc(100vh-96px)] max-w-[calc(100vw-96px)] animate-grow rounded-[12px] bg-white ring-1 ring-white/15"
            />
          </div>
        </Layer>
      )}
    </>
  );
}
