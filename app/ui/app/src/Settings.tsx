import { useEffect, useRef, useState, type ReactNode } from "react";
import { DesktopApps } from "./Apps";
import { call, computer } from "./bridge";
import {
  keep,
  refresh,
  refreshAccount,
  setPrefs,
  showThinking,
  signOut,
  signedOut,
  toast,
  useKept,
  useStore,
  autoWorks,
} from "./store";
import type { Ollama } from "./types";
import { Avatar, Page, Pill, Switch, Tag } from "./ui";
import { Drawn } from "./icons";

// lengths are the context lengths to choose from. 0 is the server's own, by
// how much memory the computer has.
const lengths = [0, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

// Settings is a page of its own, laid out as the Ollama app's Settings
// always were: the account, then how Ollama runs, then where chats work,
// then the desktop apps. It shows all at once, from what the app loaded as
// it started (useKept), and each change saves at once, and says so.
export function Settings() {
  const app = useStore((s) => s.app);
  const out = useStore(signedOut);
  const auto = useStore(autoWorks);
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

  // reset puts every setting on the page back as it was at first.
  const reset = async () => {
    setResetting(true);
    try {
      keep("ollama", await call<Ollama>("ollama.reset"));
      showThinking(false);
      const first = { agent: false, mode: "ask", webSearch: false } as const;
      if (await setPrefs({ ...first, appearance: "" })) flash();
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

  const reviewer = auto
    ? `A model on this ${computer} reviews its own, so nothing leaves it.`
    : `A model on this ${computer} reviews its own, which takes a context window of 128k.`;
  return (
    <Page>
      <fieldset
        data-beside
        disabled={resetting}
        aria-busy={resetting}
        className="mx-auto flex max-w-4xl flex-col gap-4 border-0 px-10 pt-[calc(var(--bar)+26px)] pb-12"
      >
        <h1 className="m-0 mb-2 text-[28px] font-semibold">Settings</h1>
        <AccountCard />
        {o && (
          <Card>
            <Row
              icon="cloud"
              label="Cloud"
              detail={
                o.cloudLocked
                  ? `Off because OLLAMA_NO_CLOUD is set on this ${computer}.`
                  : "Use bigger models in Ollama's cloud, and web search."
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
            {app && o.cloud && !out && (
              <Row
                icon="globe"
                label="Web search"
                detail="Let models search the web and read pages to answer."
                control={
                  <Switch
                    label="Web search"
                    checked={app.prefs.webSearch}
                    onChange={(webSearch) => prefs({ webSearch })}
                  />
                }
              />
            )}
            {app?.host.updates && (
              <Row
                icon="arrow.down.circle"
                label="Update automatically"
                detail={
                  o.autoUpdate
                    ? "New versions download, then wait for you to restart."
                    : "New versions wait for you to download them."
                }
                control={
                  <Switch
                    label="Update automatically"
                    checked={o.autoUpdate}
                    onChange={(autoUpdate) => change({ autoUpdate })}
                  />
                }
              />
            )}
            <Row
              icon="wifi"
              label="Share with other devices"
              detail={`Computers and phones on your network can use the models on this ${computer}.`}
              control={
                <Switch
                  label="Share with other devices"
                  checked={o.expose}
                  onChange={(expose) => change({ expose })}
                />
              }
            />
            <ThinkingRow />
            {app && (
              <Row
                icon="circle.lefthalf"
                label="Appearance"
                detail={`Light, dark, or the same as this ${computer}.`}
                control={
                  <Choice
                    label="Appearance"
                    options={{ "": "Auto", light: "Light", dark: "Dark" }}
                    value={app.prefs.appearance}
                    onChange={(appearance) => prefs({ appearance })}
                  />
                }
              />
            )}
            <Row
              icon="folder"
              label="Model location"
              detail="Models can be large. Pick a disk with room."
            >
              <Path
                value={o.models}
                browse={
                  app?.host.folders &&
                  (() =>
                    browse("Model location", (models) => change({ models })))
                }
              />
            </Row>
            <Row
              icon="gearshape"
              label="Context window"
              detail="More lets a model use longer chats and bigger files, and takes more memory."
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
              icon="terminal"
              label="Agent mode"
              tag="Preview"
              detail={`Let chats work in a folder on this ${computer}: read and edit files, run commands, and show what changed.`}
              control={
                <Switch
                  label="Agent mode"
                  checked={app.prefs.agent}
                  onChange={(agent) => prefs({ agent })}
                />
              }
            />
            {app.prefs.agent && (
              <Row
                icon="lock.shield"
                label="Auto review"
                detail={`A reviewer checks each action before it runs, and asks you only when it isn't sure. It sees your recent messages and the action. ${reviewer}`}
                control={
                  <Switch
                    label="Auto review"
                    checked={app.prefs.mode === "auto"}
                    onChange={(on) => prefs({ mode: on ? "auto" : "ask" })}
                  />
                }
              />
            )}
          </Card>
        )}
        {app?.host.apps && (
          <section
            aria-labelledby="apps-heading"
            className="flex flex-col gap-2"
          >
            <h2
              id="apps-heading"
              className="m-0 text-[13px] font-normal text-muted"
            >
              Apps
            </h2>
            <DesktopApps />
          </section>
        )}
        <div className="flex items-center justify-between gap-4">
          {/* Help, which the account menu had. */}
          <nav className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] whitespace-nowrap text-muted">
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
          className="toast fixed bottom-4 left-[calc(50%+var(--edge,0px)/2)] z-50 m-0 -translate-x-1/2 animate-fade rounded-full px-3.5 py-1.5 text-[13px]"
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
          {account.signinUrl && <Pill href={account.signinUrl}>Sign in</Pill>}
        </div>
      )}
    </Card>
  );
}

function Card({ children }: { children: ReactNode }) {
  return (
    <div className="flex flex-col gap-4 rounded-xl border border-line p-4">
      {children}
    </div>
  );
}

// Row is one setting: its icon, what it is, and its control at the right
// or, for a path or the context length, under the words.
function Row({
  icon,
  label,
  tag,
  detail,
  control,
  children,
}: {
  icon: string;
  label: string;
  tag?: string;
  detail: string;
  control?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="flex items-start gap-3">
      <span className="mt-0.5">
        <Drawn name={icon} />
      </span>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2 text-[14px]/6 font-medium">
          {label}
          {tag && <Tag>{tag}</Tag>}
        </div>
        <div className="text-[14px]/6 text-muted">{detail}</div>
        {children && <div className="mt-2">{children}</div>}
      </div>
      {control && <div className="shrink-0 pt-0.5">{control}</div>}
    </div>
  );
}

// Choice is a few options side by side, with the one chosen in grey.
function Choice<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: Record<T, string>;
  value: T;
  onChange(v: T): void;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className="flex rounded-full border border-line2 p-[2px] text-[13px]/[22px]"
    >
      {(Object.keys(options) as T[]).map((v) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={v === value}
          onClick={() => v !== value && onChange(v)}
          className={`rounded-full px-3 ${v === value ? "bg-active text-ink" : "text-muted hover:text-ink"}`}
        >
          {options[v]}
        </button>
      ))}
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
        className="h-9 min-w-0 flex-1 rounded-lg border border-line2 bg-page px-3 text-[14px] text-ink outline-none"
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
        aria-label="Context window"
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

// ThinkingRow shows or hides what models thought, as View > Show Thinking
// does on a Mac.
function ThinkingRow() {
  const on = useStore((s) => s.thinking);
  return (
    <Row
      icon="lightbulb"
      label="Show thinking"
      detail="See what a model thought before it answered."
      control={
        <Switch label="Show thinking" checked={on} onChange={showThinking} />
      }
    />
  );
}
