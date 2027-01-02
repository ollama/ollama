import { useState } from "react";
import { useKept } from "./store";
import type { Launched } from "./types";
import { Icon, Page, copy } from "./ui";

// desktop are the apps that keep using Ollama's models until they're told not to,
// which come first, with how.
const desktop = ["claude-desktop", "chatgpt"];

// Apps is the page of apps that use Ollama's models, each with the command that
// starts it, to copy.
export function Apps() {
  const [list] = useKept("apps");
  const first = list?.filter((a) => desktop.includes(a.id)) ?? [];
  const rest = list?.filter((a) => !desktop.includes(a.id)) ?? [];

  return (
    <Page>
      <div
        data-beside
        className="mx-auto flex max-w-[760px] flex-col gap-7 px-10 pt-[calc(var(--bar)+26px)] pb-10"
      >
        <h1 className="m-0 text-[28px] font-semibold">Apps</h1>
        {!list && <div className="text-[13px] text-muted">Loading apps…</div>}
        {!!first.length && (
          <section className="@container">
            {first.map((a) => (
              <Row key={a.id} app={a} />
            ))}
            <p className="mt-3 mb-0 ml-[46px] text-[13px] text-muted select-text">
              To restore Claude Desktop or ChatGPT to previous settings, use{" "}
              <code className="font-mono text-[12px]">--restore</code>
            </p>
          </section>
        )}
        {!!rest.length && (
          <section className="@container">
            {rest.map((a) => (
              <Row key={a.id} app={a} />
            ))}
          </section>
        )}
      </div>
    </Page>
  );
}

function Row({ app: a }: { app: Launched }) {
  return (
    <div className="flex items-center gap-3 border-b border-line py-[9px] last:border-0 @max-[520px]:flex-wrap">
      <AppMark id={a.id} name={a.name} />
      <div className="min-w-0 flex-1 @max-[520px]:basis-[calc(100%-46px)]">
        <div className="flex items-center gap-2 text-[14.5px] font-medium">
          {a.name}
          {a.installed && a.id !== "terminal" && (
            <span className="rounded-full bg-green-bg px-2 py-px text-[11.5px] font-medium text-green">
              Installed
            </span>
          )}
        </div>
        <div className="mt-0.5 text-[13px] text-muted">{a.description}</div>
      </div>
      <Command text={a.command} />
    </div>
  );
}

// Command is what to type in a terminal, with a button that copies it.
function Command({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex shrink-0 items-center gap-3 @max-[520px]:ml-[46px] @max-[520px]:gap-1">
      <code className="rounded-lg border border-line bg-hover px-2 py-1 font-mono text-[12.5px] whitespace-nowrap select-text @max-[520px]:text-[11.5px]">
        {text}
      </code>
      <button
        type="button"
        title={`Copy ${text}`}
        aria-label={`Copy ${text}`}
        onClick={() => {
          copy(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        }}
        className="grid size-[34px] place-items-center rounded-[10px] text-text2 hover:bg-hover"
      >
        <Icon name={copied ? "checkmark" : "square.on.square"} size={12} />
      </button>
    </div>
  );
}

const icons: Record<string, string> = {
  "claude-desktop": "claude",
  chatgpt: "codex",
  claude: "claude-code",
  codex: "codex-color",
  openclaw: "openclaw",
  opencode: "opencode",
  hermes: "hermes-agent",
  "hermes-desktop": "hermes-agent",
  droid: "droid",
  pi: "pi",
  cline: "cline",
  copilot: "copilot",
  omp: "oh-my-pi",
  dsh: "deepseek-harness",
  pool: "poolside",
  qwen: "qwen-code",
};

// black are the icons that are only black, which are white in dark mode.
const black = ["codex", "cline", "copilot"];

// AppMark is an app's icon, or the first letter of its name.
function AppMark({ id, name }: { id: string; name: string }) {
  return (
    <span className="grid size-[34px] shrink-0 place-items-center rounded-[10px] bg-hover font-semibold text-text2">
      {id === "terminal" ? (
        <Icon name="terminal" size={15} />
      ) : icons[id] ? (
        <img
          src={`/launch-icons/${icons[id]}.svg`}
          alt=""
          className={`size-[22px] ${black.includes(icons[id]) ? "dark:invert" : ""}`}
        />
      ) : (
        name[0]
      )}
    </span>
  );
}
