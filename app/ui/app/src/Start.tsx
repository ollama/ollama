import { useEffect, useRef, useState, type ReactNode } from "react";

// late is when people should be in bed.
const late = () => new Date().getHours() >= 23 || new Date().getHours() < 5;

// Hello is what a new chat shows over the message box, which has text in it:
// the carrot, and beside it what it says. They make way for the commands.
export function Hello({
  text,
  says,
  incognito,
}: {
  text: string;
  says: ReactNode;
  incognito?: boolean;
}) {
  return (
    <div className="absolute right-5 bottom-full left-7 flex cursor-default items-end gap-3.5 in-[:has(>[role=listbox])]:hidden">
      <Carrot text={text} disguised={incognito} />
      <div className={`min-w-0 ${incognito ? "mb-1.5" : "mb-1"}`}>{says}</div>
    </div>
  );
}

export function Greeting({ incognito }: { incognito?: boolean }) {
  const [night] = useState(late);
  return (
    <h1 className="m-0 truncate text-[20px]/7 font-semibold">
      {incognito
        ? "You're incognito"
        : night
          ? "Still up?"
          : "What should we dig into?"}
    </h1>
  );
}

// IncognitoNote is well below the message box, which stays where it is in any
// new chat.
export function IncognitoNote() {
  return (
    <p className="absolute inset-x-6 top-full m-0 mt-8 text-center text-[13px]/5 text-muted">
      This chat isn't saved. It's gone when you leave or quit.
    </p>
  );
}

// The top of the terminal's carrot (cmd/tui/chat), whose pixels are twice as
// tall as they are wide.
const carrot = ["..g.gg.g..", ".hggggggd.", "hhoooooodd", ".hddooood."];
const colors: Record<string, string> = {
  g: "#5faf5f",
  h: "#ffaf5f",
  o: "#ff8700",
  d: "#d75f00",
};

// bright is whether it has turned light since the carrot last saw.
let bright = false;
const light = matchMedia("(prefers-color-scheme: light)");
light.addEventListener("change", () => (bright = light.matches));

// Carrot looks over the message box from behind it. Only its eyes move: it
// blinks, reads along as the person types, winks when it's clicked, puts on
// sunglasses for a moment once it turns light, and late at night it sleeps
// until there's something to read. In an incognito chat it's in disguise, in a
// hat and sunglasses, and looks over those when it's clicked.
function Carrot({ text, disguised }: { text: string; disguised?: boolean }) {
  const [night] = useState(() => !disguised && late());
  const [doing, setDoing] = useState("");
  const timer = useRef(0);
  const act = (what: string, ms: number) => {
    setDoing(what);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setDoing(""), ms);
  };

  useEffect(() => {
    if (text) act("reads", 1400);
  }, [text]);
  useEffect(() => {
    const shades = () => {
      if (bright) act("shades", 2600);
      bright = false;
    };
    shades();
    light.addEventListener("change", shades);
    return () => {
      light.removeEventListener("change", shades);
      clearTimeout(timer.current);
    };
  }, []);

  const asleep = night && !text;
  useEffect(() => {
    if (doing || asleep) return;
    const t = setTimeout(() => act("blinks", 130), 4000 + 4000 * Math.random());
    return () => clearTimeout(t);
  }, [doing, asleep]);

  const eye = (x: number, shut = false) => (
    <rect
      x={x}
      y={shut ? 4.6 : 4}
      width="1"
      height={shut ? 0.6 : 1.4}
      fill={shut ? "#7a3200" : "#141414"}
    />
  );
  const shut = doing === "blinks" || (asleep && !doing);
  const at = doing === "reads" ? along(text) : 1;
  const shades = disguised || doing === "shades";
  const over = disguised && doing === "winks";
  return (
    <svg
      viewBox={disguised ? "-1 -1.4 12 9.4" : "0 0 10 8"}
      aria-hidden
      shapeRendering="crispEdges"
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => act("winks", disguised ? 900 : 420)}
      className={`relative -z-10 shrink-0 ${disguised ? "-mx-[5px] -mb-0.5 h-[47px]" : "-mb-2.5 h-10"}`}
    >
      {carrot.flatMap((row, y) =>
        [...row].map(
          (c, x) =>
            colors[c] && (
              <rect
                key={`${x},${y}`}
                x={x}
                y={y * 2}
                width="1.02"
                height="2.02"
                fill={colors[c]}
              />
            ),
        ),
      )}
      {(!shades || over) && (
        <>
          {eye(3 + at, shut)}
          {eye(6 + at, shut || (doing === "winks" && !over))}
        </>
      )}
      {shades && (
        <g transform={over ? "translate(0 1.4)" : undefined}>
          <path fill="#141414" d="M1 3.8h8v2H6V4.6H5v1.2H2V4.6H1z" />
          {/* What shines in them moves along as it reads. */}
          <path fill="#6b6b6b" d={`M${1 + at} 4.2h1v.6h-1zm4 0h1v.6h-1z`} />
        </g>
      )}
      {disguised && (
        <>
          <path fill="#6b6b6b" d="M1-1.4h8v3h2v.9H-1v-.9h2z" />
          <path fill="#2d2d2d" d="M1 .6h8v1H1z" />
          <path fill="#8a8a8a" d="M2-1.4h2v.7H2z" />
        </>
      )}
      {/* The message box's shadow. */}
      <rect
        x={disguised ? 1 : 0}
        y={disguised ? 7 : 5.4}
        width={disguised ? 8 : 10}
        height="0.6"
        opacity="0.22"
      />
    </svg>
  );
}

// along is how far along its line the end of the text is, from 0 to 2.
function along(text: string): number {
  const box = document.getElementById("composer");
  const pen = document.createElement("canvas").getContext("2d");
  if (!box || !pen) return 0;
  pen.font = getComputedStyle(box).font;
  const line = pen.measureText(text.slice(text.lastIndexOf("\n") + 1)).width;
  return Math.floor((3 * (line % box.clientWidth)) / box.clientWidth);
}
