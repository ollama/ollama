import { windows } from "./bridge";
import { Layer, panel } from "./Menu";
import { agentMode, showKeys, useStore } from "./store";

// keys are the hotkeys, as a Mac writes them. Those marked go with agent mode.
const keys: [string, [string, string, "agent"?][]][] = [
  [
    "Chats",
    [
      ["New chat", "⌘N"],
      ["Open chat 1–9", "⌘1–9"],
      ["Incognito chat", "⇧⌘N"],
      ["Search", "⌘K"],
      ["Pin", "⇧⌘P"],
      ["Archive", "⇧⌘A"],
      ["Previous and next chat", "⇧⌘[ ⇧⌘]"],
      ["Back and forward", "⌘[ ⌘]"],
    ],
  ],
  [
    "Messages",
    [
      ["Stop", "Esc"],
      ["Allow", "⌘↩", "agent"],
      ["Always allow", "⇧⌘↩", "agent"],
      ["Edit your last message", "↑"],
      ["Commands", "/"],
      ["Mention a file", "@", "agent"],
    ],
  ],
  [
    "Model and folder",
    [
      ["Choose the model", "⇧⌘M"],
      ["Switch between Ask and Auto", "⇧Tab", "agent"],
      ["Choose the folder", "⌘O", "agent"],
      ["See what changed", "⇧⌘D", "agent"],
    ],
  ],
  [
    "Window",
    [
      ["Show or hide the sidebar", "⌘B"],
      ["Show or hide the environment", "⌥⌘B", "agent"],
      ["Show or hide thinking", "⌃T"],
      ["Find", "⌘F"],
      ["Settings", "⌘,"],
      ["Keyboard shortcuts", "⌘/"],
    ],
  ],
];

// named is a hotkey as this computer writes it.
export const named = (key: string) =>
  windows
    ? key
        .replace(/⇧⌘/g, "Ctrl+Shift+")
        .replace(/⌥⌘/g, "Ctrl+Alt+")
        .replace(/[⌘⌃]/g, "Ctrl+")
        .replace(/⇧/g, "Shift+")
        .replace(/↩/g, "Enter")
    : key;

// Keys is the list of hotkeys, over the window. Windows spells keys out
// (Ctrl+Shift+N), so there it's wider.
export function Keys() {
  const open = useStore((s) => s.keys);
  const works = useStore(agentMode);
  if (!open) return null;
  return (
    <Layer onClose={() => showKeys(false)}>
      <div
        role="dialog"
        aria-label="Keyboard shortcuts"
        className={`${panel} top-1/2 left-1/2 grid max-h-[85vh] w-[620px] max-w-[calc(100vw-48px)] win:w-[700px] -translate-1/2 animate-grow grid-cols-2 gap-x-10 gap-y-5 !p-6`}
      >
        {keys.map(([title, rows]) => (
          <section key={title}>
            <h2 className="m-0 mb-1.5 text-[12.5px] font-normal text-muted">
              {/* Folders are agent mode's. */}
              {works ? title : title.replace(" and folder", "")}
            </h2>
            {rows
              .filter(([, , only]) => works || !only)
              .map(([what, key]) => (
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
