import { useEffect, useRef, useState, type ReactNode } from "react";
import { DesktopApps } from "./Apps";
import { call } from "./bridge";
import {
  askFirst,
  keep,
  refresh,
  refreshAccount,
  setAskFirst,
  setPrefs,
  showThinking,
  signOut,
  toast,
  useKept,
  useStore,
} from "./store";
import type { Ollama } from "./types";
import { Avatar, Icon, Page, Pill, Switch } from "./ui";

// lengths are the context lengths to choose from. 0 is the server's own, by
// how much memory the computer has.
const lengths = [0, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

// Settings is a page of its own, laid out as the Ollama app's Settings
// always were: the account, then how Ollama runs, then where chats work,
// then the desktop apps. It shows all at once, from what the app loaded as
// it started (useKept), and each change saves at once, and says so.
export function Settings() {
  const app = useStore((s) => s.app);
  const asked = useStore((s) => s.asked);
  const [o, oError] = useKept("ollama");
  const [claude, claudeError] = useKept("claude");
  const [chatgpt, chatgptError] = useKept("chatgpt");
  const [resetting, setResetting] = useState(false);
  const [saved, flash] = useSaved();
  useEffect(() => {
    refreshAccount();
  }, []);

  const change = async (next: Partial<Ollama>) => {
    if (!o) return;
    keep("ollama", { ...o, ...next });
    try {
      keep(
        "ollama",
        await call<Ollama>("ollama.set", { ollama: { ...o, ...next } }),
      );
      flash();
    } catch (err) {
      toast(err);
      refresh("ollama").catch(() => {});
    }
  };

  const browse = async (title: string, use: (path: string) => void) => {
    try {
      const { path } = await call<{ path: string }>("folder.pick", { title });
      if (path) use(path);
    } catch (err) {
      toast(err);
    }
  };

  const prefs = async (p: Parameters<typeof setPrefs>[0]) => {
    if (await setPrefs(p)) flash();
  };

  const reset = async () => {
    setResetting(true);
    try {
      keep("ollama", await call<Ollama>("ollama.reset"));
      flash();
    } catch (err) {
      toast(err);
    }
    setResetting(false);
  };

  // The page waits for everything it shows, so nothing fills in after. What
  // couldn't be read doesn't hold it up: the app's cards say what went
  // wrong, and the Ollama card is left out.
  const has = (v: unknown, err?: string) => v !== undefined || !!err;
  const ready =
    !!app &&
    asked &&
    has(o, oError) &&
    (!app.host.apps ||
      (has(claude, claudeError) && has(chatgpt, chatgptError)));
  if (!ready) return <section className="flex-1" />;

  return (
    <Page>
      <fieldset
        data-beside
        disabled={resetting}
        aria-busy={resetting}
        className="mx-auto flex max-w-4xl flex-col gap-4 border-0 px-10 pt-[calc(var(--bar)+26px)] pb-12"
      >
        <h1 className="m-0 mb-2 text-[28px] font-semibold tracking-[-0.6px]">
          Settings
        </h1>
        <AccountCard />
        {o && (
          <Card>
            <Row
              icon="cloud"
              label="Cloud"
              detail={
                o.cloudLocked
                  ? "The OLLAMA_NO_CLOUD environment variable is currently forcing cloud off."
                  : "Enable cloud models and web search."
              }
              control={
                <Switch
                  label="Cloud"
                  checked={o.cloud}
                  disabled={o.cloudLocked}
                  onChange={(cloud) => change({ cloud })}
                />
              }
            />
            {o.cloud && <AskFirstRow />}
            {app?.host.updates && (
              <Row
                icon="arrow.down.circle"
                label="Auto-download updates"
                detail={
                  o.autoUpdate
                    ? "Automatically download updates when available."
                    : "Updates will not be downloaded automatically."
                }
                control={
                  <Switch
                    label="Auto-download updates"
                    checked={o.autoUpdate}
                    onChange={(autoUpdate) => change({ autoUpdate })}
                  />
                }
              />
            )}
            <Row
              icon="wifi"
              label="Expose Ollama to the network"
              detail="Allow other devices or services to access Ollama."
              control={
                <Switch
                  label="Expose Ollama to the network"
                  checked={o.expose}
                  onChange={(expose) => change({ expose })}
                />
              }
            />
            <ThinkingRow />
            <Row
              icon="folder"
              label="Model location"
              detail="Location where models are stored."
            >
              <Path
                value={o.models}
                browse={
                  app?.host.folders &&
                  (() =>
                    browse("Where models are kept", (models) =>
                      change({ models }),
                    ))
                }
              />
            </Row>
            <Row
              icon="gearshape"
              label="Context length"
              detail="Context length determines how much of your conversation local LLMs can remember and use to generate responses."
            >
              <Stops
                value={o.contextLength}
                usual={o.defaultContextLength}
                onChange={(contextLength) => change({ contextLength })}
              />
            </Row>
          </Card>
        )}
        {app && (
          <Card>
            <Row
              icon="lock.shield"
              label="Auto review"
              detail="Check tool calls against your request before they run. The reviewer runs in Ollama's cloud and receives recent requests and proposed tool arguments."
              control={
                <Switch
                  label="Auto review"
                  checked={app.prefs.mode === "auto"}
                  onChange={(on) => prefs({ mode: on ? "auto" : "ask" })}
                />
              }
            />
          </Card>
        )}
        {app?.host.apps && (
          <section
            aria-labelledby="apps-heading"
            className="flex flex-col gap-2"
          >
            <h2
              id="apps-heading"
              className="m-0 text-xs font-medium tracking-wider text-subtle uppercase"
            >
              Apps
            </h2>
            <DesktopApps />
          </section>
        )}
        <div className="flex items-center justify-between gap-4">
          {/* Help, which the account menu had. */}
          <nav className="flex gap-4 text-[13px] text-muted">
            {(
              [
                ["Documentation", "https://docs.ollama.com"],
                ["Send feedback", "https://github.com/ollama/ollama/issues"],
                ["About Ollama", "https://ollama.com"],
              ] as const
            ).map(([label, href]) => (
              <a
                key={href}
                href={href}
                target="_blank"
                rel="noreferrer"
                className="hover:text-ink"
              >
                {label}
              </a>
            ))}
          </nav>
          <Pill onClick={reset} disabled={resetting || !o}>
            {resetting ? "Resetting…" : "Reset to defaults"}
          </Pill>
        </div>
      </fieldset>
      {saved && (
        <p
          role="status"
          className="fixed bottom-4 left-1/2 z-50 m-0 -translate-x-1/2 animate-fade rounded-md bg-green-500 px-2 py-0.5 text-[13px] font-medium text-white dark:bg-green-600"
        >
          Saved
        </p>
      )}
    </Page>
  );
}

// useSaved shows "Saved" for a moment after a change.
function useSaved(): [boolean, () => void] {
  const [saved, setSaved] = useState(false);
  const timer = useRef(0);
  useEffect(() => () => clearTimeout(timer.current), []);
  return [
    saved,
    () => {
      setSaved(true);
      clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setSaved(false), 1500);
    },
  ];
}

// AccountCard is who's signed in, or a way to sign in.
function AccountCard() {
  const account = useStore((s) => s.account);

  return (
    <Card>
      {!account ? (
        <div>
          <div className="text-[14px]/6 font-medium">Ollama account</div>
          <div className="text-[14px]/6 text-muted">
            Couldn't reach your account. Is Ollama running?
          </div>
        </div>
      ) : account.signedIn ? (
        <div className="flex items-center justify-between gap-4">
          <div className="min-w-0">
            <div className="text-[14px]/6 font-medium">{account.name}</div>
            <div className="text-[14px]/6 text-muted">{account.email}</div>
            <div className="mt-2 flex gap-2">
              {(account.plan || "free") === "free" && (
                <Pill primary href="https://ollama.com/upgrade">
                  Upgrade
                </Pill>
              )}
              <Pill href="https://ollama.com/settings">Manage</Pill>
              <Pill onClick={signOut}>Sign out</Pill>
            </div>
          </div>
          <Avatar src={account.avatar} name={account.name} size={40} />
        </div>
      ) : (
        <div className="flex items-center justify-between gap-4">
          <div>
            <div className="text-[14px]/6 font-medium">Ollama account</div>
            <div className="text-[14px]/6 text-muted">Not connected</div>
          </div>
          {account.signinUrl && <Pill href={account.signinUrl}>Sign In</Pill>}
        </div>
      )}
    </Card>
  );
}

function Card({ children }: { children: ReactNode }) {
  return (
    <div className="flex flex-col gap-4 rounded-xl border border-line bg-card p-4">
      {children}
    </div>
  );
}

// Row is one setting: its icon, what it is, and its control at the right
// or, for a path or the context length, under the words.
function Row({
  icon,
  label,
  detail,
  control,
  children,
}: {
  icon: string;
  label: string;
  detail: string;
  control?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="flex items-start gap-3">
      {/* Icons are as wide as they're drawn, so a column keeps the text even. */}
      <span className="mt-1 grid h-4 w-5 shrink-0 place-items-center text-ink">
        <Icon name={icon} size={16} />
      </span>
      <div className="min-w-0 flex-1">
        <div className="text-[14px]/6 font-medium">{label}</div>
        <div className="text-[14px]/6 text-muted">{detail}</div>
        {children && <div className="mt-2">{children}</div>}
      </div>
      {control && <div className="shrink-0 pt-0.5">{control}</div>}
    </div>
  );
}

// Path is a folder, and a button to choose another.
function Path({
  value,
  browse,
}: {
  value: string;
  browse?: false | (() => void);
}) {
  return (
    <div className="flex items-center gap-2">
      <input
        readOnly
        value={value}
        aria-label="Folder"
        className="h-9 min-w-0 flex-1 rounded-lg border border-line2 bg-card px-3 text-[14px] text-ink outline-none"
      />
      {browse && (
        <Pill onClick={browse} className="shrink-0">
          Browse
        </Pill>
      )}
    </div>
  );
}

// Stops is the context length's slider: a track with a stop for each
// length, and a knob on the one chosen. Dragging moves the knob, and
// letting go chooses. The first leaves it to the server, whose own length
// (usual) shows on hover when the app knows it. A length between stops, set
// some other way, shows at the one below.
function Stops({
  value,
  usual,
  onChange,
}: {
  value: number;
  usual?: number;
  onChange(v: number): void;
}) {
  const [at, setAt] = useState(value);
  const track = useRef<HTMLDivElement>(null);
  useEffect(() => setAt(value), [value]);
  const stop = at
    ? Math.max(
        1,
        lengths.findLastIndex((l) => l <= at),
      )
    : 0;
  const name = (l: number) => (l ? `${Math.round(l / 1024)}k` : "Auto");

  const nearest = (x: number) => {
    const r = track.current!.getBoundingClientRect();
    const i = Math.round(((x - r.left) / r.width) * (lengths.length - 1));
    return lengths[Math.max(0, Math.min(i, lengths.length - 1))];
  };

  return (
    <div className="pt-1">
      <div
        ref={track}
        role="slider"
        aria-label="Context length"
        aria-valuemin={lengths[0]}
        aria-valuemax={lengths[lengths.length - 1]}
        aria-valuenow={at}
        aria-valuetext={name(at)}
        tabIndex={0}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          setAt(nearest(e.clientX));
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            setAt(nearest(e.clientX));
          }
        }}
        onPointerUp={(e) => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const v = nearest(e.clientX);
          setAt(v);
          if (v !== value) onChange(v);
        }}
        onKeyDown={(e) => {
          const i =
            stop +
            (e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0);
          if (i < 0 || i >= lengths.length || lengths[i] === at) return;
          e.preventDefault();
          onChange(lengths[i]);
        }}
        className="relative mx-3.5 h-5 cursor-pointer rounded-full outline-none focus-visible:ring-2 focus-visible:ring-blue"
      >
        <div className="absolute inset-x-0 top-2 h-1 rounded-full bg-active" />
        {lengths.map((l, i) => (
          <div
            key={l}
            className="absolute top-0 grid size-5 -translate-x-1/2 place-items-center"
            style={{ left: `${(i / (lengths.length - 1)) * 100}%` }}
          >
            {i === stop && (
              <div className="size-4 rounded-full border border-subtle bg-white shadow-xs" />
            )}
          </div>
        ))}
      </div>
      <div className="relative mx-3.5 mt-1 h-4">
        {lengths.map((l, i) => (
          <span
            key={l}
            title={!l && usual ? `${name(usual)} on this computer` : undefined}
            className="absolute -translate-x-1/2 text-xs text-muted"
            style={{ left: `${(i / (lengths.length - 1)) * 100}%` }}
          >
            {name(l)}
          </span>
        ))}
      </div>
    </div>
  );
}

// AskFirstRow turns on or off asking before a message goes to a model in
// Ollama Cloud, which the chat's question can turn off too.
function AskFirstRow() {
  const [on, setOn] = useState(askFirst);
  return (
    <Row
      icon="lock.shield"
      label="Ask before sending to the cloud"
      detail="A message for a cloud model waits for your OK before it leaves this computer."
      control={
        <Switch
          label="Ask before sending to the cloud"
          checked={on}
          onChange={(next) => {
            setAskFirst(next);
            setOn(next);
          }}
        />
      }
    />
  );
}

// ThinkingRow shows or hides what models thought, as View > Show Thinking
// does on a Mac.
function ThinkingRow() {
  const on = useStore((s) => s.thinking);
  return (
    <Row
      icon="lightbulb"
      label="Show thinking"
      detail="Show what a thinking model thought before it answered."
      control={
        <Switch label="Show thinking" checked={on} onChange={showThinking} />
      }
    />
  );
}
