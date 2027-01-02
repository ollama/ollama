import { useEffect, useRef, useState, type ReactNode } from "react";
import { call, linux, windows } from "./bridge";
import {
  refreshAccount,
  setOllama,
  setPrefs,
  setStartAtLogin,
  showThinking,
  signOut,
  signedOut,
  toast,
  up,
  useKept,
  useStore,
} from "./store";
import type { Ollama } from "./types";
import { Avatar, Choice, Page, Pill, Switch, Tag } from "./ui";
import { Drawn } from "./icons";

// lengths are the context lengths to choose from. 0 is the server's own, by
// how much memory the computer has.
const lengths = [0, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

// readOnly says why the app can't change how Ollama runs.
const readOnly = {
  system:
    "Ollama is managed by the system service. Edit its unit, then run sudo systemctl daemon-reload && sudo systemctl restart ollama.",
  external:
    "Ollama is running outside a service, so the app can't change how it runs.",
  remote: "Ollama is on another computer, so the app can't change how it runs.",
};

// Settings is a page of its own, laid out as the Ollama app's Settings
// always were: the account, then how Ollama runs, then where chats work.
// It shows all at once, from what the app loaded as it started (useKept), and
// each change saves at once, and says so.
export function Settings() {
  const app = useStore((s) => s.app);
  const out = useStore(signedOut);
  const asked = useStore((s) => s.asked);
  const [o, oError] = useKept("ollama");
  const [startup, startupError] = useKept("startup");
  const [changingStartup, setChangingStartup] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [saved, flash] = useSaved();
  useEffect(() => {
    refreshAccount();
  }, []);

  const change = async (next: Partial<Ollama>) => {
    if (!o) return;
    try {
      await setOllama(next);
      if (next.cloud !== undefined) up();
      flash();
    } catch (err) {
      toast(err);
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

  const startAtLogin = async (enabled: boolean) => {
    setChangingStartup(true);
    if (await setStartAtLogin(enabled)) flash();
    setChangingStartup(false);
  };

  // reset puts every setting on the page back as it was at first.
  const reset = async () => {
    setResetting(true);
    try {
      await setOllama("reset");
      showThinking(true);
      const first = {
        agent: false,
        webSearch: false,
        developer: false,
      } as const;
      if (await setPrefs({ ...first, appearance: "" })) flash();
    } catch (err) {
      toast(err);
    }
    setResetting(false);
  };

  // The page waits for everything it shows, so nothing fills in after. If
  // the Ollama card's settings couldn't be read, it's left out.
  if (
    !app ||
    !asked ||
    (!o && !oError) ||
    (startup === undefined && !startupError)
  )
    return <section className="flex-1" />;

  let startupDetail = "Run Ollama in the background when you sign in.";
  if (startupError) {
    startupDetail = "Couldn't check whether Ollama starts at login.";
  } else if (startup?.locked) {
    startupDetail = linux
      ? "Turned off in your desktop's startup settings."
      : windows
        ? "Enable Ollama in Task Manager under Startup apps."
        : "Allow Ollama in System Settings under Login Items.";
  }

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
        {o?.readOnly && (
          <Card>
            <p role="status" className="m-0 text-[14px]/6 text-muted">
              {readOnly[o.managedBy as keyof typeof readOnly] ??
                "There's no Ollama service the app can change."}
            </p>
          </Card>
        )}
        {o && (
          <Card>
            <Row
              icon="cloud"
              label="Cloud"
              detail={
                o.cloudLocked
                  ? "Turned off by OLLAMA_NO_CLOUD."
                  : "Use cloud models and web search."
              }
              control={
                <Switch
                  label="Cloud"
                  checked={o.cloud}
                  disabled={o.cloudLocked || o.readOnly}
                  onChange={(cloud) => change({ cloud })}
                />
              }
            />
            {app && o.cloud && !out && (
              <Row
                icon="globe"
                label="Web search"
                detail="Let models search the web."
                control={
                  <Switch
                    label="Web search"
                    checked={app.prefs.webSearch}
                    onChange={(webSearch) => prefs({ webSearch })}
                  />
                }
              />
            )}
            {(startup || startupError) && (
              <Row
                icon="power"
                label="Start at login"
                detail={startupDetail}
                control={
                  <Switch
                    label="Start at login"
                    checked={!!startup?.enabled}
                    disabled={
                      changingStartup || !!startupError || startup?.locked
                    }
                    onChange={startAtLogin}
                  />
                }
              />
            )}
            {app?.host.updates && (
              <Row
                icon="arrow.down.circle"
                label="Update automatically"
                detail="Download updates when they're available."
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
              detail={"Let other devices on your network use your models."}
              control={
                <Switch
                  label="Share with other devices"
                  checked={o.expose}
                  disabled={o.readOnly}
                  onChange={(expose) => change({ expose })}
                />
              }
            />
            <ThinkingRow />
            {app && (
              <Row
                icon="circle.lefthalf"
                label="Appearance"
                detail={"Choose light, dark, or match your system."}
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
              detail="Where your models are stored."
            >
              <Path
                value={o.models}
                browse={
                  !o.readOnly &&
                  app?.host.folders &&
                  (() =>
                    browse("Model location", (models) => change({ models })))
                }
              />
            </Row>
            <Row
              icon="gearshape"
              label="Context window"
              detail="A bigger window fits longer chats and files but uses more memory."
            >
              <Stops
                disabled={o.readOnly}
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
              detail={"Let models edit files and run commands in a folder."}
              control={
                <Switch
                  label="Agent mode"
                  checked={app.prefs.agent}
                  onChange={(agent) => prefs({ agent })}
                />
              }
            />
            <Row
              icon="curlybraces"
              label="Developer mode"
              detail="See the API request and stats behind each reply."
              control={
                <Switch
                  label="Developer mode"
                  checked={app.prefs.developer}
                  onChange={(developer) => prefs({ developer })}
                />
              }
            />
          </Card>
        )}
        <div className="flex items-center justify-between gap-4">
          {/* Help, which the account menu had. */}
          <nav className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] whitespace-nowrap text-muted">
            {(
              [
                ["Documentation", "https://docs.ollama.com"],
                ["Send feedback", "https://github.com/ollama/ollama/issues"],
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
            <button
              type="button"
              className="hover:text-ink"
              onClick={() =>
                call("app.licenses").catch(() =>
                  toast("Could not open the license file."),
                )
              }
            >
              Open source licenses
            </button>
          </nav>
          <Pill onClick={reset} disabled={resetting || changingStartup || !o}>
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
            Couldn't load your account.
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
  disabled,
  onChange,
}: {
  value: number;
  usual?: number;
  disabled?: boolean;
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
        aria-disabled={disabled}
        tabIndex={disabled ? -1 : 0}
        inert={disabled}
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
          if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
          const i = stop + (e.key === "ArrowRight" ? 1 : -1);
          if (i < 0 || i >= lengths.length || lengths[i] === at) return;
          e.preventDefault();
          onChange(lengths[i]);
        }}
        className="relative mx-3.5 h-5 cursor-pointer rounded-full outline-none focus-visible:ring-2 focus-visible:ring-blue aria-disabled:cursor-default aria-disabled:opacity-50"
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
      detail="See how a model thinks before it answers."
      control={
        <Switch label="Show thinking" checked={on} onChange={showThinking} />
      }
    />
  );
}
