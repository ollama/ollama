import { useEffect, useState, type ReactNode } from "react";
import { Bubble, Separator, Typing } from "./Blocks";
import { windows } from "./bridge";
import { focusComposer } from "./Composer";
import { send, useStore } from "./store";
import type { Summary } from "./types";
import { shortTime } from "./ui";

// The first tasks Ollama offers in a new chat.
const starters = [
  {
    title: "Tidy up my Downloads folder",
    prompt:
      "Look through my Downloads folder and suggest how to tidy it up. Don't move or delete anything yet.",
  },
  {
    title: "Find what's taking up space",
    prompt:
      "Find the largest files and folders in my home folder, and tell me what's taking up space.",
  },
  {
    title: "Summarize a document",
    prompt: "Summarize the newest PDF in my Downloads folder.",
  },
];

const computer = windows ? "PC" : "Mac";

// Welcome is Ollama's greeting at the top of every chat: who
// it is, how it works, and a first task to pick. The first time, its
// messages arrive one at a time, after typing dots; after that, and in a
// chat with messages, it shows at once. The task a chat began with stays,
// and once someone starts with something else, the choices go.
const greetedKey = "greeted";

export function Welcome({ chat, first }: { chat: Summary; first?: string }) {
  const name = useStore((s) => s.app?.user.firstName);
  const begun = first !== undefined || !!chat.status;
  const [shown, setShown] = useState(
    begun || localStorage.getItem(greetedKey) ? 3 : 0,
  );
  const [at] = useState(() => (begun ? Date.parse(chat.started) : Date.now()));

  useEffect(() => {
    if (begun) return setShown(3);
    if (shown >= 3) {
      localStorage.setItem(greetedKey, "1");
      return;
    }
    const timer = setTimeout(
      () => setShown(shown + 1),
      [900, 1650, 1250][shown],
    );
    return () => clearTimeout(timer);
  }, [shown, begun]);

  const picked =
    first === undefined
      ? ""
      : (starters.find((s) => s.prompt === first)?.title ?? "Something else");

  return (
    <div className="flex flex-col gap-3">
      <Separator>{day(at)}</Separator>
      {shown > 0 && (
        <Bubble>
          Hi{name ? ` ${name}` : ""}! I'm Ollama, and I'm here to take work off
          your plate.
        </Bubble>
      )}
      {shown > 1 && (
        <Bubble>
          A little about me:
          <div className="mt-2 flex flex-col gap-2">
            {[
              `I run on your ${computer}, so your files never have to leave it.`,
              "I can read your files and run commands, and I ask before I change anything.",
            ].map((p) => (
              <div
                key={p}
                className="before:mr-2 before:text-muted before:content-['•']"
              >
                {p}
              </div>
            ))}
          </div>
        </Bubble>
      )}
      {shown > 2 && picked !== "Something else" && (
        <div className="w-fit rounded-[18px] bg-bubble p-2">
          <div
            className={`px-2 pt-1 pb-2 font-semibold ${picked ? "text-muted" : "text-ink"}`}
          >
            What should we do first?
          </div>
          {starters.map(
            (s, i) =>
              (!picked || picked === s.title) && (
                <Choice
                  key={s.title}
                  letter={i}
                  picked={picked === s.title}
                  onClick={() => send(s.prompt, s.title)}
                >
                  {s.title}
                </Choice>
              ),
          )}
          {!picked && (
            <Choice letter={starters.length} muted onClick={focusComposer}>
              Something else
            </Choice>
          )}
        </div>
      )}
      {shown < 3 && <Typing />}
    </div>
  );
}

// day is when, today, or on another day.
function day(at: number) {
  const d = new Date(at);
  if (d.toDateString() === new Date().toDateString())
    return `Today ${shortTime(at)}`;
  return `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${shortTime(at)}`;
}

// Choice is a lettered choice in a bubble. The one picked stays, its letter
// in blue.
function Choice({
  letter,
  picked,
  muted,
  onClick,
  children,
}: {
  letter: number;
  picked?: boolean;
  muted?: boolean;
  onClick(): void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={picked}
      className={`flex w-full items-center gap-3 rounded-[10px] px-2 py-1.5 text-left text-[15px] hover:enabled:bg-black/4 ${muted ? "text-muted" : ""}`}
    >
      <span
        className={`grid size-6 shrink-0 place-items-center rounded-md border text-[11.5px] font-medium ${picked ? "border-transparent bg-blue text-white" : "border-line bg-page text-muted"}`}
      >
        {String.fromCharCode(65 + letter)}
      </span>
      <span>{children}</span>
    </button>
  );
}
