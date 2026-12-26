import { useState, type ReactNode } from "react";
import { call } from "./bridge";
import { keep, refresh, toast, useKept, useStore } from "./store";
import type {
  ChatGPTModels,
  ChatGPTResult,
  Claude,
  ClaudeResult,
} from "./types";
import { Icon, Page, Pill, Spinner, modelName, copy } from "./ui";

// Apps is the page of apps that use Ollama's models: Claude
// and ChatGPT, which the Mac app connects, and the apps started from a
// terminal, each with its command to copy.
export function Apps() {
  const host = useStore((s) => s.app?.host);
  const [list] = useKept("apps");
  const [copied, setCopied] = useState("");

  return (
    <Page>
      <div
        data-beside
        className="mx-auto flex max-w-[760px] flex-col gap-7 px-10 pt-[calc(var(--bar)+26px)] pb-10"
      >
        <div>
          <h1 className="m-0 text-[28px] font-semibold">Apps</h1>
          <p className="mt-2 text-[15px] text-text2">
            Use Ollama's models in the apps you already use.
          </p>
        </div>
        {!list && <div className="text-[13px] text-muted">Loading apps…</div>}
        {host?.apps && (
          <div className="flex flex-col gap-2">
            <DesktopApps />
          </div>
        )}
        {list && (
          <section>
            <h2 className="mt-2 mb-1 text-[15px] font-semibold">
              Start from a terminal
            </h2>
            <p className="mb-2.5 text-[13px] text-muted">
              Copy a command, then paste it in a terminal. The app starts with
              Ollama's models.
            </p>
            {list.launched.map((a) => (
              <div
                key={a.id}
                className="flex items-center gap-3 border-b border-line py-[9px] last:border-0"
              >
                <AppMark id={a.id} name={a.name} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-[14.5px] font-medium">
                    {a.name}
                    {a.installed && a.id !== "terminal" && (
                      <span className="rounded-full bg-green-bg px-2 py-px text-[11.5px] font-medium text-green">
                        Installed
                      </span>
                    )}
                  </div>
                  <div className="mt-0.5 text-[13px] text-muted">
                    {a.description}
                  </div>
                </div>
                <code className="shrink-0 rounded-lg border border-line bg-hover px-2 py-1 font-mono text-[12.5px] select-text">
                  {a.command}
                </code>
                <button
                  type="button"
                  title={`Copy ${a.command}`}
                  aria-label={`Copy ${a.command}`}
                  onClick={() => {
                    copy(a.command);
                    setCopied(a.id);
                    setTimeout(() => setCopied(""), 1500);
                  }}
                  className="grid size-[34px] place-items-center rounded-[10px] text-text2 hover:bg-hover"
                >
                  <Icon
                    name={copied === a.id ? "checkmark" : "square.on.square"}
                    size={12}
                  />
                </button>
              </div>
            ))}
          </section>
        )}
      </div>
    </Page>
  );
}

const icons: Record<string, string> = {
  claude: "claude",
  chatgpt: "codex",
  "launch:claude": "claude-code",
  "launch:codex": "codex-color",
  "launch:openclaw": "openclaw",
  "launch:opencode": "opencode",
  "launch:hermes": "hermes-agent",
  "launch:hermes-desktop": "hermes-agent",
  "launch:droid": "droid",
  "launch:pi": "pi",
  "launch:cline": "cline",
  "launch:copilot": "copilot",
  "launch:omp": "oh-my-pi",
  "launch:dsh": "deepseek-harness",
  "launch:pool": "poolside",
  "launch:qwen": "qwen-code",
};

// black are the icons that are only black, which are white in dark mode.
const black = ["codex", "cline", "copilot"];

// AppMark is an app's icon, or the first letter of its name.
function AppMark({ id, name }: { id: string; name: string }) {
  const key = id === "claude" || id === "chatgpt" ? id : "launch:" + id;
  return (
    <span className="grid size-[34px] shrink-0 place-items-center rounded-[10px] bg-hover font-semibold text-text2">
      {id === "terminal" ? (
        <Icon name="terminal" size={15} />
      ) : icons[key] ? (
        <img
          src={`/launch-icons/${icons[key]}.svg`}
          alt=""
          className={`size-[22px] ${black.includes(icons[key]) ? "dark:invert" : ""}`}
        />
      ) : (
        name[0]
      )}
    </span>
  );
}

// DesktopApps are Claude's and ChatGPT's cards. Changing what an app uses
// may need it to restart, which the person confirms first.
export function DesktopApps() {
  return (
    <>
      <ClaudeCard />
      <ChatGPTCard />
    </>
  );
}

function Card({
  id,
  name,
  line,
  busy,
  spinner,
  actions,
  problem,
  children,
}: {
  id: string;
  name: string;
  line: string;
  busy: boolean;
  spinner?: boolean;
  actions: [string, () => void, boolean?][];
  problem?: string;
  children?: ReactNode;
}) {
  return (
    <section className="flex flex-col gap-2.5 rounded-2xl border border-line px-4 py-3.5">
      <div className="flex items-center gap-3">
        <AppMark id={id} name={name} />
        <div className="min-w-0 flex-1">
          <div className="text-[14.5px] font-medium">{name}</div>
          <div className="mt-0.5 text-[13px] text-muted">{line}</div>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          {spinner && <Spinner small />}
          {actions.map(([label, f, primary]) => (
            <Pill key={label} primary={primary} disabled={busy} onClick={f}>
              {label}
            </Pill>
          ))}
        </div>
      </div>
      {problem && <div className="text-[13px] text-red">{problem}</div>}
      {children && (
        <div className="flex flex-col gap-1.5 border-t border-line pt-2.5">
          {children}
        </div>
      )}
    </section>
  );
}

const linkButton =
  "self-start text-[13px] text-muted underline underline-offset-2";

const claudeRestart =
  "Restart Claude Desktop to use Ollama? Any work in progress will stop.";
const claudeRemove =
  "Restart Claude Desktop to remove Ollama? Any work in progress will stop.";

function ClaudeCard() {
  const [s, failed] = useKept("claude");
  const setS = (c: Claude) => keep("claude", c);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");

  // act runs an action, asking to restart Claude when it has to.
  const act = async (
    action: string,
    args: object = {},
    restart = claudeRestart,
  ) => {
    setBusy(true);
    setProblem("");
    try {
      let r = await call<ClaudeResult | string>(`apps.${action}`, {
        app: "claude",
        args,
      });
      if (
        typeof r === "object" &&
        r.restartConfirmationRequired &&
        window.confirm(restart)
      ) {
        r = await call<ClaudeResult>(`apps.${action}`, {
          app: "claude",
          args: { ...args, restart: true },
        });
      }
      if (typeof r === "object") {
        setS(r.status);
        if (r.error && !r.restartConfirmationRequired) setProblem(r.error);
      } else if (r === "failed") {
        setProblem("Claude couldn't be installed.");
      }
    } catch (err) {
      setProblem((err as Error).message);
    }
    setBusy(false);
  };

  let line = "Use Ollama's models in Claude Desktop";
  const actions: [string, () => void, boolean?][] = [];
  if (s && !s.supported) line = "Claude Desktop needs a newer Mac to connect";
  else if (s && !s.installed)
    actions.push([
      busy ? "Opening…" : "Install Claude",
      () => act("install"),
      true,
    ]);
  else if (s && !s.connected)
    actions.push([
      busy ? "Connecting…" : "Connect",
      () => act("connect", { on: true }),
      true,
    ]);
  else if (s) {
    line = s.running
      ? `Connected · ${s.routedRequests || 0} requests from Claude`
      : "Connected · Claude isn't open";
    actions.push(["Open Claude", () => act("open")]);
    actions.push([
      busy ? "Working…" : "Disconnect",
      () => act("connect", { on: false }, claudeRemove),
    ]);
  }
  const error =
    problem ||
    failed ||
    s?.error ||
    (s?.portConflict
      ? "Another app is using the port Ollama connects Claude through."
      : s?.startFailed
        ? "Ollama couldn't start Claude's connection."
        : "");

  return (
    <Card
      id="claude"
      name="Claude"
      line={line}
      busy={busy}
      spinner={!s}
      actions={actions}
      problem={error}
    >
      {s?.connected && (
        <>
          <div className="text-[13.5px] font-semibold">Models</div>
          <div className="text-[13px] text-muted">
            Claude asks for these models; Ollama runs the ones you pick.
          </div>
          {(s.mappings ?? []).map((route) => (
            <label
              key={route.routeId}
              className="flex items-center gap-2.5 text-[13.5px]"
            >
              <span className="w-[90px] shrink-0 text-text2">
                {route.routeName}
              </span>
              <span className="relative flex flex-1 items-center">
                <select
                  value={route.model ?? ""}
                  disabled={busy}
                  onChange={(e) => {
                    const mappings = Object.fromEntries(
                      (s.mappings ?? []).map((r) => [r.routeId, r.model ?? ""]),
                    );
                    mappings[route.routeId] = e.target.value;
                    act("mappings", { mappings });
                  }}
                  className="w-full appearance-none rounded-[10px] border border-line2 bg-page py-[7px] pr-8 pl-3 text-[13.5px] text-ink"
                >
                  {!route.model && (
                    <option value="" disabled>
                      Choose a model
                    </option>
                  )}
                  {(s.models ?? []).map((m) => (
                    <option
                      key={m.name}
                      value={m.name}
                      disabled={m.availability !== "available"}
                    >
                      {(m.displayName || modelName(m.name)) +
                        (m.availability !== "available"
                          ? ` (${m.reason || "unavailable"})`
                          : "")}
                    </option>
                  ))}
                </select>
                <Icon
                  name="chevron.down"
                  size={14}
                  className="pointer-events-none absolute right-2.5 text-muted"
                />
              </span>
            </label>
          ))}
          {!(s.mappings ?? []).length && (
            <div className="text-[13px] text-muted">
              Open Claude once, and its models show here.
            </div>
          )}
          <label className="flex items-center gap-2 text-[13.5px]">
            <input
              type="checkbox"
              checked={s.autoMode}
              disabled={busy}
              onChange={(e) => act("autoMode", { on: e.target.checked })}
            />
            Let Claude decide when to ask before making changes
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => act("resetMappings")}
            className={linkButton}
          >
            Reset models
          </button>
        </>
      )}
    </Card>
  );
}

const chatgptAdd =
  "Restart ChatGPT to add Ollama models? Any work in progress will stop.";
const chatgptRemove =
  "Restart ChatGPT to remove Ollama models? Any work in progress will stop.";
const chatgptUpdate =
  "Restart ChatGPT to update Ollama models? Any work in progress will stop.";

function ChatGPTCard() {
  const [s, failed] = useKept("chatgpt");
  const [draft, setDraft] = useState<string[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");

  const connect = async (on: boolean) => {
    setBusy(true);
    setProblem("");
    try {
      let r = await call<ChatGPTResult>("apps.connect", {
        app: "chatgpt",
        args: { on },
      });
      if (
        r.restartConfirmationRequired &&
        window.confirm(on ? chatgptAdd : chatgptRemove)
      ) {
        r = await call<ChatGPTResult>("apps.connect", {
          app: "chatgpt",
          args: { on, restart: true },
        });
      }
      if (r.error) setProblem(r.error);
      await refresh("chatgpt");
    } catch (err) {
      setProblem((err as Error).message);
    }
    setBusy(false);
  };

  const save = async (action: "models" | "resetModels", models?: string[]) => {
    setBusy(true);
    setProblem("");
    try {
      let r = await call<ChatGPTModels>(`apps.${action}`, {
        app: "chatgpt",
        args: { models },
      });
      if (r.restartConfirmationRequired && window.confirm(chatgptUpdate)) {
        r = await call<ChatGPTModels>(`apps.${action}`, {
          app: "chatgpt",
          args: { models, restart: true },
        });
      }
      if (r.error) setProblem(r.error);
      else setDraft(null);
      if (s) keep("chatgpt", { ...s, models: r });
    } catch (err) {
      setProblem((err as Error).message);
    }
    setBusy(false);
  };

  const st = s?.status;
  const settings = s?.models.settings;
  let line = "Add Ollama's models to ChatGPT";
  const actions: [string, () => void, boolean?][] = [];
  if (st && !st.supported) line = "ChatGPT needs a newer Mac to connect";
  else if (st && !st.installed)
    actions.push([
      busy ? "Opening…" : "Install ChatGPT",
      () => call("apps.install", { app: "chatgpt" }).catch(toast),
      true,
    ]);
  else if (st && !st.connected)
    actions.push([busy ? "Connecting…" : "Connect", () => connect(true), true]);
  else if (st) {
    line = st.disconnectPending
      ? "Disconnecting when ChatGPT restarts"
      : st.running
        ? `Connected · ${st.requests || 0} requests from ChatGPT`
        : "Connected · ChatGPT isn't open";
    actions.push([busy ? "Working…" : "Disconnect", () => connect(false)]);
  }
  const picked = new Set(draft ?? settings?.selected ?? []);
  const max = settings?.maxModels || 1;

  return (
    <Card
      id="chatgpt"
      name="ChatGPT"
      line={line}
      busy={busy}
      spinner={!s}
      actions={actions}
      problem={problem || failed || s?.models.warning}
    >
      {st?.connected && settings && (
        <>
          <div className="text-[13.5px] font-semibold">Models</div>
          <div className="text-[13px] text-muted">
            ChatGPT can use up to {max} of Ollama's models.
          </div>
          {settings.models.map((m) => {
            const on = picked.has(m.name);
            return (
              <label
                key={m.name}
                className="flex items-center gap-2 text-[13.5px]"
              >
                <input
                  type="checkbox"
                  checked={on}
                  disabled={
                    busy ||
                    (!on &&
                      (m.availability !== "available" || picked.size >= max))
                  }
                  onChange={() => {
                    const next = new Set(picked);
                    if (on) next.delete(m.name);
                    else next.add(m.name);
                    setDraft([...next]);
                  }}
                />
                {(m.displayName || modelName(m.name)) +
                  (m.recommended ? " · Recommended" : "") +
                  (m.availability !== "available"
                    ? ` · ${m.reason || "unavailable"}`
                    : "")}
              </label>
            );
          })}
          {st.running && (
            <div className="text-[13px] text-muted">
              ChatGPT restarts to use Ollama. Anything it's doing stops.
            </div>
          )}
          <div className="flex items-center gap-1.5">
            <Pill
              primary
              disabled={busy || !draft || !picked.size}
              onClick={() => save("models", [...picked])}
            >
              {busy ? "Saving…" : "Save"}
            </Pill>
            <button
              type="button"
              disabled={busy}
              onClick={() => save("resetModels")}
              className={linkButton}
            >
              Use recommended models
            </button>
          </div>
        </>
      )}
    </Card>
  );
}
