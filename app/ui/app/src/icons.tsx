import { useSyncExternalStore } from "react";
import { mac } from "./bridge";

// Icons are SF Symbols, sized and weighted as Swift's
// Image(systemName:).font(.system(size:weight:)). On
// a Mac the window draws each symbol (window_darwin.m serves
// /symbol/<name>?size=&weight= as an image at three times its size), and
// the page paints it in the text's color through a mask, at the symbol's
// own size. Elsewhere (Windows, Linux, and a browser during `npm run dev`) a line
// drawing of the same name stands in.

export type Weight = "regular" | "medium" | "semibold" | "bold";

const symbols = mac && !!window.webkit?.messageHandlers?.ollama;

// The drawings, on the design guide's 24-point grid.
const drawings: Record<string, string> = {
  // The welcome's three, as the app before had them (Heroicons, MIT).
  "app.terminal":
    '<path d="m6.75 7.5 3 2.25-3 2.25m4.5 0h3m-9 8.25h13.5A2.25 2.25 0 0 0 21 18V6a2.25 2.25 0 0 0-2.25-2.25H5.25A2.25 2.25 0 0 0 3 6v12a2.25 2.25 0 0 0 2.25 2.25Z"/>',
  swap: '<path d="M7.5 21 3 16.5m0 0L7.5 12M3 16.5h13.5m0-13.5L21 7.5m0 0L16.5 12M21 7.5H7.5"/>',
  shield:
    '<path d="M9 12.75 11.25 15 15 9.75m-3-7.036A11.959 11.959 0 0 1 3.598 6 11.99 11.99 0 0 0 3 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285Z"/>',
  pencil:
    '<path d="M15.9 4.1a2.1 2.1 0 0 1 3 0l1 1a2.1 2.1 0 0 1 0 3L8.4 19.6l-5 1 1-5zM13.6 6.4l4 4"/>',
  person:
    '<circle cx="12" cy="8" r="4"/><path d="M4.5 20.5c.9-3.7 3.8-5.5 7.5-5.5s6.6 1.8 7.5 5.5"/>',
  "square.grid.2x2":
    '<rect x="3.6" y="3.6" width="6.9" height="6.9" rx="2"/><rect x="3.6" y="13.5" width="6.9" height="6.9" rx="2"/><rect x="13.5" y="3.6" width="6.9" height="6.9" rx="2"/><rect x="13.5" y="13.5" width="6.9" height="6.9" rx="2"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  doc: '<path d="M7 3.5h6.5L18 8v12.5H7z"/><path d="M13.5 3.5V8H18"/>',
  lightbulb:
    '<path d="M9.5 18h5M10.5 21h3"/><path d="M12 3.5a5.8 5.8 0 0 0-3.4 10.5c.6.5 1 1.2 1 2v.5h4.8V16c0-.8.4-1.5 1-2A5.8 5.8 0 0 0 12 3.5z"/>',
  "arrow.up": '<path d="M12 19V5.5M6.5 11 12 5.5l5.5 5.5"/>',
  "arrow.down": '<path d="M12 5v13.5M6.5 13l5.5 5.5 5.5-5.5"/>',
  "stop.fill":
    '<rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none"/>',
  xmark: '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
  "chevron.down": '<path d="M7 10l5 5 5-5"/>',
  "chevron.right": '<path d="M10 7l5 5-5 5"/>',
  "chevron.left": '<path d="M14 7l-5 5 5 5"/>',
  checkmark: '<path d="M5.5 12.5l4 4 9-9.5"/>',
  forward:
    '<path d="M3.6 7.1Q3.6 5.6 4.77 6.54L10.65 11.31Q11.5 12 10.65 12.69L4.77 17.46Q3.6 18.4 3.6 16.9zM12.7 7.1Q12.7 5.6 13.87 6.54L19.75 11.31Q20.6 12 19.75 12.69L13.87 17.46Q12.7 18.4 12.7 16.9z"/>',
  "hand.raised":
    '<path d="M7.9 12.6V6.3a1.55 1.55 0 0 1 3.1 0v-1.5a1.55 1.55 0 0 1 3.1 0v1.5a1.55 1.55 0 0 1 3.1 0v2.4a1.55 1.55 0 0 1 3.1 0v5.6a7 7 0 0 1-7 7h-.9a6.6 6.6 0 0 1-5.4-2.8l-3-4.4a1.6 1.6 0 0 1 2.5-2z M11 6.3v5M14.1 6.3v5M17.2 8.7v3.2"/>',
  cube: '<path d="M10.35 3.75Q12 2.8 13.65 3.75L18.32 6.45Q19.97 7.4 19.97 9.3L19.97 14.7Q19.97 16.6 18.32 17.55L13.65 20.25Q12 21.2 10.35 20.25L5.68 17.55Q4.03 16.6 4.03 14.7L4.03 9.3Q4.03 7.4 5.68 6.45zM4.48 7.7L12 12l7.52 -4.3M12 12v8.8"/>',
  cloud:
    '<path d="M7.5 19h9.5a4.5 4.5 0 0 0 .4-9 6 6 0 0 0-11.6 1.6A3.8 3.8 0 0 0 7.5 19z"/>',
  gearshape:
    '<circle cx="12" cy="12" r="2.9"/><path d="M9.44 5.58Q10.37 5.19 10.46 4.2L10.48 4.01Q10.58 3.01 11.58 3.01L12.42 3.01Q13.42 3.01 13.52 4.01L13.54 4.2Q13.63 5.19 14.56 5.58L14.73 5.65Q15.66 6.03 16.43 5.4L16.58 5.27Q17.35 4.64 18.06 5.35L18.65 5.94Q19.36 6.65 18.73 7.42L18.6 7.57Q17.97 8.34 18.35 9.27L18.42 9.44Q18.81 10.37 19.8 10.46L19.99 10.48Q20.99 10.58 20.99 11.58L20.99 12.42Q20.99 13.42 19.99 13.52L19.8 13.54Q18.81 13.63 18.42 14.56L18.35 14.73Q17.97 15.66 18.6 16.43L18.73 16.58Q19.36 17.35 18.65 18.06L18.06 18.65Q17.35 19.36 16.58 18.73L16.43 18.6Q15.66 17.97 14.73 18.35L14.56 18.42Q13.63 18.81 13.54 19.8L13.52 19.99Q13.42 20.99 12.42 20.99L11.58 20.99Q10.58 20.99 10.48 19.99L10.46 19.8Q10.37 18.81 9.44 18.42L9.27 18.35Q8.34 17.97 7.57 18.6L7.42 18.73Q6.65 19.36 5.94 18.65L5.35 18.06Q4.64 17.35 5.27 16.58L5.4 16.43Q6.03 15.66 5.65 14.73L5.58 14.56Q5.19 13.63 4.2 13.54L4.01 13.52Q3.01 13.42 3.01 12.42L3.01 11.58Q3.01 10.58 4.01 10.48L4.2 10.46Q5.19 10.37 5.58 9.44L5.65 9.27Q6.03 8.34 5.4 7.57L5.27 7.42Q4.64 6.65 5.35 5.94L5.94 5.35Q6.65 4.64 7.42 5.27L7.57 5.4Q8.34 6.03 9.27 5.65z"/>',
  folder:
    '<path d="M3 7.3a2.5 2.5 0 0 1 2.5-2.5h3a2.5 2.5 0 0 1 1.9.9l.8.9a1.5 1.5 0 0 0 1.1.5h6.2A2.5 2.5 0 0 1 21 9.6v7.1a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 16.7z"/>',
  magnifyingglass: '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.6-4.6"/>',
  globe:
    '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.5 3.8 5.6 3.8 9s-1.3 6.5-3.8 9c-2.5-2.5-3.8-5.6-3.8-9S9.5 5.5 12 3z"/>',
  "square.on.square":
    '<rect x="8.5" y="8.5" width="12" height="12" rx="2.6"/><path d="M15.5 8.5V6.1a2.6 2.6 0 0 0-2.6-2.6H6.1a2.6 2.6 0 0 0-2.6 2.6v6.8a2.6 2.6 0 0 0 2.6 2.6h2.4"/>',
  terminal:
    '<rect x="3" y="4.4" width="18" height="15.2" rx="3"/><path d="M7.4 9.4l2.7 2.6-2.7 2.6M12.6 14.8h4"/>',
  curlybraces:
    '<path d="M9 4H8a2.5 2.5 0 0 0-2.5 2.5v3A2.5 2.5 0 0 1 3.5 12a2.5 2.5 0 0 1 2 2.5v3A2.5 2.5 0 0 0 8 20h1M15 4h1a2.5 2.5 0 0 1 2.5 2.5v3a2.5 2.5 0 0 0 2 2.5 2.5 2.5 0 0 0-2 2.5v3A2.5 2.5 0 0 1 16 20h-1"/>',
  "info.circle":
    '<circle cx="12" cy="12" r="8.5"/><path d="M12 11.2v5M12 7.9h.01"/>',
  pin: '<path d="M9.2 3.2h5.6M10 3.2v6.2l-3 3.3a1 1 0 0 0-.2.6v1.2h10.4v-1.2a1 1 0 0 0-.2-.6l-3-3.3V3.2M12 14.5v6.3"/>',
  "pin.slash":
    '<path d="M9.2 3.2h5.6M10 3.2v6.2l-3 3.3a1 1 0 0 0-.2.6v1.2h10.4v-1.2a1 1 0 0 0-.2-.6l-3-3.3V3.2M12 14.5v6.3M3.8 3.8l16.4 16.4"/>',
  archivebox:
    '<rect x="3" y="4" width="18" height="4.8" rx="1.5"/><path d="M4.7 8.8v8.7a2.5 2.5 0 0 0 2.5 2.5h9.6a2.5 2.5 0 0 0 2.5-2.5V8.8M9.8 12.8h4.4"/>',
  trash:
    '<path d="M3.8 6.6h16.4M9 6.6V4.9a1.6 1.6 0 0 1 1.6-1.6h2.8A1.6 1.6 0 0 1 15 4.9v1.7M5.6 6.6l.8 11.9a2.3 2.3 0 0 0 2.3 2.1h6.6a2.3 2.3 0 0 0 2.3-2.1l.8-11.9M10 10.8v5.6M14 10.8v5.6"/>',
  ellipsis: '<path d="M6 12h.01M12 12h.01M18 12h.01" stroke-width="2.6"/>',
  "lock.shield":
    '<path d="M12 3l7.4 2.7v5.5c0 4.5-3 8.4-7.4 9.8-4.4-1.4-7.4-5.3-7.4-9.8V5.7z"/><path d="M8.8 12l2.3 2.3 4.2-4.4"/>',
  "lock.shield.fill":
    '<path d="M12 3.2l7 2.8v5.2c0 4.4-2.9 8.3-7 9.6-4.1-1.3-7-5.2-7-9.6V6z" fill="currentColor"/><rect x="9.5" y="11" width="5" height="4" rx=".8" fill="var(--color-page)" stroke="none"/><path d="M10.6 11V9.8a1.4 1.4 0 0 1 2.8 0V11" stroke="var(--color-page)"/>',
  photo:
    '<path d="m2.25 15.75 5.159-5.159a2.25 2.25 0 0 1 3.182 0l5.159 5.159m-1.5-1.5 1.409-1.409a2.25 2.25 0 0 1 3.182 0l2.909 2.909m-18 3.75h16.5a1.5 1.5 0 0 0 1.5-1.5V6a1.5 1.5 0 0 0-1.5-1.5H3.75A1.5 1.5 0 0 0 2.25 6v12a1.5 1.5 0 0 0 1.5 1.5Zm10.5-11.25h.008v.008h-.008V8.25Zm.375 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Z"/>',
  wifi: '<path d="M2.6 9.2a13.6 13.6 0 0 1 18.8 0M5.8 12.7a9 9 0 0 1 12.4 0M9 16.1a4.4 4.4 0 0 1 6 0"/><circle cx="12" cy="19.4" r="1.1" fill="currentColor" stroke="none"/>',
  "arrow.down.circle":
    '<circle cx="12" cy="12" r="9"/><path d="M12 7.6v8.6M8.4 12.7l3.6 3.6 3.6-3.6"/>',
  power: '<path d="M12 3v9M7 5.6a8.5 8.5 0 1 0 10 0"/>',
  "square.and.arrow.down":
    '<path d="M12 3v12m-5-5 5 5 5-5M3 13v5a3 3 0 0 0 3 3h12a3 3 0 0 0 3-3v-5"/>',
  "square.and.arrow.up":
    '<path d="M12 14.5v-11M8 7l4-3.5 4 3.5"/><path d="M8 10.5H6.5A2 2 0 0 0 4.5 12.5v6A2 2 0 0 0 6.5 20.5h11a2 2 0 0 0 2-2v-6a2 2 0 0 0-2-2H16"/>',
  "circle.lefthalf":
    '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor"/>',
  sparkle:
    '<path d="M12 4l1.8 5.2L19 11l-5.2 1.8L12 18l-1.8-5.2L5 11l5.2-1.8z"/>',
  "exclamationmark.triangle":
    '<path d="M12 4.5l8.5 15h-17z"/><path d="M12 10v4.5M12 17h.01"/>',
  "arrow.up.left.and.arrow.down.right":
    '<path d="M10.5 10.5L5 5M5 9.5V5h4.5M13.5 13.5L19 19M19 14.5V19h-4.5"/>',
  "arrow.down.right.and.arrow.up.left":
    '<path d="M5 5l5.5 5.5M10.5 6v4.5H6M19 19l-5.5-5.5M13.5 18v-4.5H18"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
  "person.crop.circle":
    '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="10" r="3"/><path d="M6.5 18.2a6.5 6.5 0 0 1 11 0"/>',
};

drawings["hand.raised.fill"] = drawings["hand.raised"];

const strokes: Record<Weight, number> = {
  regular: 1.7,
  medium: 1.9,
  semibold: 2.1,
  bold: 2.4,
};

// The size each symbol draws at, which the page learns from its image and
// keeps, so the next launch lays icons out at once.
const sizesKey = "symbol-sizes";
const sizes: Record<string, [number, number]> = JSON.parse(
  localStorage.getItem(sizesKey) || "{}",
);
const loading = new Set<string>();
const missing = new Set<string>();
const subscribers = new Set<() => void>();
let measured = 0;

// scale is the symbols' pixels per point: the screen's, which zooming the
// page raises, so they're drawn again sharp when it changes, as when the
// window moves to another screen.
let scale = pixels();
function pixels() {
  return Math.min(8, Math.max(2, Math.ceil(devicePixelRatio)));
}
function watchScale() {
  matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener(
    "change",
    () => {
      scale = pixels();
      changed();
      watchScale();
    },
    { once: true },
  );
}
if (symbols) watchScale();

function changed() {
  measured++;
  for (const s of subscribers) s();
}

// measure learns a symbol's size from its image: key is the symbol at
// any scale, and src the image at this one.
function measure(key: string, src: string, at: number) {
  if (loading.has(key)) return;
  loading.add(key);
  const img = new Image();
  img.onload = () => {
    sizes[key] = [img.naturalWidth / at, img.naturalHeight / at];
    localStorage.setItem(sizesKey, JSON.stringify(sizes));
    changed();
  };
  // A symbol this Mac doesn't know is a sparkle.
  img.onerror = () => {
    missing.add(key);
    changed();
  };
  img.src = src;
}

function useMeasured() {
  return useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => measured,
  );
}

export function Icon({
  name,
  size = 13,
  weight = "regular",
  className = "",
}: {
  name: string;
  size?: number;
  weight?: Weight;
  className?: string;
}) {
  useMeasured();
  if (name === "sidebar") return <Side size={size} className={className} />;
  if (name === "panel") {
    return <Side size={size} className={`-scale-x-100 ${className}`} />;
  }
  if (name === "changes") return <Changes size={size} className={className} />;
  if (name === "branch") return <Branch size={size} className={className} />;
  if (name === "pencil") return <Pencil size={size} className={className} />;
  if (name === "ghost") return <Ghost size={size} className={className} />;
  if (symbols) {
    const symbol = (n: string) =>
      `ollama-app://app/symbol/${encodeURIComponent(n)}?size=${size}&weight=${weight}`;
    let key = symbol(name);
    if (missing.has(key)) key = symbol("sparkle");
    const url = `${key}&scale=${scale}`;
    const known = sizes[key];
    if (!known) measure(key, url, scale);
    const [w, h] = known ?? [size, size];
    return (
      <span
        aria-hidden
        className={`inline-block shrink-0 bg-current align-middle ${className}`}
        style={{
          width: w,
          height: h,
          maskImage: `url("${url}")`,
          WebkitMaskImage: `url("${url}")`,
          maskSize: known ? "100% 100%" : "contain",
          WebkitMaskSize: known ? "100% 100%" : "contain",
          maskRepeat: "no-repeat",
          WebkitMaskRepeat: "no-repeat",
          maskPosition: "center",
          WebkitMaskPosition: "center",
        }}
      />
    );
  }
  const px = Math.round(size * 1.2);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokes[weight]}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className={`shrink-0 ${className}`}
      dangerouslySetInnerHTML={{ __html: drawings[name] ?? drawings.sparkle }}
    />
  );
}

// Drawn is an icon beside a label, in a menu or under the message box. It's
// one of the drawings on a Mac too, as the design guide has them: they take
// the same room, and the system's symbols don't. Its line is 1.25 points at any
// size, about as thick as the text's.
export function Drawn({ name, size = 20 }: { name: string; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={30 / size}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className="shrink-0"
      dangerouslySetInnerHTML={{ __html: drawings[name] }}
    />
  );
}

// Side is the sidebar's icon, the system's, a little rounder, and turned
// around, the panel's.
function Side({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <rect x="3" y="5" width="18" height="14" rx="4.5" />
      <path d="M8.25 9.5v5" />
    </svg>
  );
}

// Changes is a plus and a minus in a square, for what changed in files.
function Changes({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <rect x="4" y="4" width="16" height="16" rx="4.5" />
      <path d="M12 7.6v4.8M9.6 10h4.8M9.6 15.6h4.8" />
    </svg>
  );
}

// Branch is a Git branch leaving its trunk.
function Branch({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <circle cx="7.5" cy="5.5" r="2.2" />
      <circle cx="7.5" cy="18.5" r="2.2" />
      <circle cx="16.5" cy="7.5" r="2.2" />
      <path d="M7.5 7.7v8.6M16.5 9.7c0 3.3-3 4.3-6 4.8-1.8.3-3 .9-3 1.8" />
    </svg>
  );
}

// Pencil is an outlined one, the app's own: the system's is a thin sliver at
// the size of a message's buttons.
function Pencil({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinejoin="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <path d="M16.2 4.2a2 2 0 0 1 2.8 0l.8.8a2 2 0 0 1 0 2.8L8.6 19 4 20l1-4.6z" />
    </svg>
  );
}

// Ghost is incognito's icon, the app's own, as SF Symbols has no ghost: a
// round head, a wavy hem, and two eyes.
function Ghost({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <path d="M5 19.5V11a7 7 0 0 1 14 0v8.5c-.8.9-1.6.9-2.33 0s-1.56-.9-2.34 0-1.55.9-2.33 0-1.55-.9-2.33 0-1.56.9-2.34 0S5.8 18.6 5 19.5z" />
      <ellipse
        cx="9.6"
        cy="11.2"
        rx="1.05"
        ry="1.45"
        fill="currentColor"
        stroke="none"
      />
      <ellipse
        cx="14.4"
        cy="11.2"
        rx="1.05"
        ry="1.45"
        fill="currentColor"
        stroke="none"
      />
    </svg>
  );
}
