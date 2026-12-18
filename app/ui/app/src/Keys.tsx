import { windows } from "./bridge";
import { Layer, panel } from "./Menu";
import { showKeys, useStore } from "./store";

// keys are the hotkeys, as a Mac writes them.
const keys: [string, [string, string][]][] = [
  [
    "Chats",
    [
      ["New chat", "⌘N"],
      ["Chats, down the list", "⌘1–9"],
      ["Incognito chat", "⇧⌘N"],
      ["Search", "⌘K"],
      ["Back and forward", "⌘[ ⌘]"],
    ],
  ],
  [
    "Messages",
    [
      ["Stop, or don't allow", "Esc"],
      ["Allow", "⌘↩"],
      ["Always allow", "⇧⌘↩"],
      ["Change your last message", "↑"],
    ],
  ],
  [
    "Working",
    [
      ["Choose the model", "⇧⌘M"],
      ["Switch between Ask and Auto", "⇧Tab"],
      ["Choose the folder", "⌘O"],
      ["See what changed", "⇧⌘D"],
    ],
  ],
  [
    "Window",
    [
      ["Show or hide the sidebar", "⌘B"],
      ["Show or hide the environment", "⌥⌘B"],
      ["Find", "⌘F"],
      ["Settings", "⌘,"],
      ["These keys", "⌘/"],
    ],
  ],
];

// named is a hotkey as this computer writes it.
export const named = (key: string) =>
  windows
    ? key
        .replace(/⇧⌘/g, "Ctrl+Shift+")
        .replace(/⌥⌘/g, "Ctrl+Alt+")
        .replace(/⌘/g, "Ctrl+")
        .replace(/⇧/g, "Shift+")
        .replace(/↩/g, "Enter")
    : key;

// Keys is the list of hotkeys, over the window.
export function Keys() {
  const open = useStore((s) => s.keys);
  if (!open) return null;
  return (
    <Layer onClose={() => showKeys(false)}>
      <div
        role="dialog"
        aria-label="Hotkeys"
        className={`${panel} top-1/2 left-1/2 grid max-h-[85vh] w-[620px] max-w-[calc(100vw-48px)] -translate-1/2 animate-grow grid-cols-2 gap-x-10 gap-y-5 !p-6`}
      >
        {keys.map(([title, rows]) => (
          <section key={title}>
            <h2 className="m-0 mb-1.5 text-[12.5px] font-normal text-muted">
              {title}
            </h2>
            {rows.map(([what, key]) => (
              <div
                key={what}
                className="flex items-center justify-between gap-4 py-1 text-[13.5px]"
              >
                {what}
                <kbd className="shrink-0 font-sans text-[13px] text-muted">
                  {named(key)}
                </kbd>
              </div>
            ))}
          </section>
        ))}
      </div>
    </Layer>
  );
}
