import { useEffect, useState } from "react";
import { DesktopApps } from "./Apps";
import { call, windows } from "./bridge";
import {
  pull,
  refreshAccount,
  refreshState,
  setPrefs,
  toast,
  useStore,
} from "./store";
import type { Model, Models } from "./types";
import { Icon, Mark, Pill, modelName } from "./ui";

const computer = windows ? "PC" : "Mac";

// Onboarding is the first run, over the whole window: hello
// and an account, a model, and on a Mac, apps.
export function Onboarding() {
  const app = useStore((s) => s.app);
  const pulls = useStore((s) => s.pulls);
  const account = useStore((s) => s.account);
  const [step, setStep] = useState(0);
  const [models, setModels] = useState<Model[] | null>(null);

  useEffect(() => {
    refreshAccount();
    call<Models>("model.list")
      .then((m) => setModels(m.models))
      .catch(toast);
  }, []);

  if (!app) return null;
  const steps = app.host.apps ? 3 : 2;
  const finish = () =>
    call("onboarding.finish").then(refreshState).catch(toast);
  const next = () => (step + 1 < steps ? setStep(step + 1) : finish());
  const name = app.user.firstName;

  const pick = (m: Model) => {
    if (!m.cloud && !m.installed && !pulls[m.name]) pull(m.name);
    setPrefs({ model: m.name, effort: "" });
  };
  const all = models ?? [];
  const sections: [string, Model[]][] = [
    [
      "On this computer",
      all.filter((m) => !m.cloud && (m.recommended || m.installed)),
    ],
    [
      "Ollama Cloud",
      account?.signedIn ? all.filter((m) => m.cloud).slice(0, 4) : [],
    ],
  ];

  return (
    <div
      data-backdrop
      data-layer
      className="fixed inset-0 z-[80] grid place-items-center overflow-y-auto bg-page px-4 py-8"
    >
      <div className="flex w-[min(520px,100%)] animate-grow flex-col gap-3">
        {step === 0 && (
          <>
            <Mark size={56} />
            <h1 className="mt-2 text-[26px] font-semibold tracking-[-0.5px]">
              {name ? `Hi ${name}, I'm Ollama.` : "Hi, I'm Ollama."}
            </h1>
            <p className="text-[15px] leading-normal text-text2">
              I run on your {computer}, so your files never have to leave it. I
              can read your files and run commands, and I ask before I change
              anything.
            </p>
            {account?.signedIn ? (
              <p className="text-[13.5px] text-muted">
                Signed in to Ollama as {account.name}.
              </p>
            ) : (
              <p className="text-[13.5px] text-muted">
                An Ollama account adds larger models in Ollama's cloud. It's
                optional.
              </p>
            )}
            <div className="mt-2 flex justify-end gap-2">
              {account && !account.signedIn && account.signinUrl && (
                <>
                  <Pill href={account.signinUrl}>Sign in</Pill>
                  <Pill href={account.signinUrl + "&signup=true"}>
                    Create an account
                  </Pill>
                </>
              )}
              <Pill primary onClick={next}>
                {account?.signedIn ? "Continue" : "Continue without an account"}
              </Pill>
            </div>
          </>
        )}
        {step === 1 && (
          <>
            <h1 className="mt-2 text-[26px] font-semibold tracking-[-0.5px]">
              Choose a model
            </h1>
            <p className="text-[15px] leading-normal text-text2">
              Ollama works with it on this {computer}. You can change it any
              time below the message box.
            </p>
            <div className="flex max-h-[340px] flex-col gap-1 overflow-y-auto">
              {!models && (
                <div className="text-[13.5px] text-muted">
                  Finding the models that fit this {computer}…
                </div>
              )}
              {sections.map(([title, list]) =>
                list.length ? (
                  <div key={title} className="flex flex-col gap-1">
                    <div className="mt-2 mb-0.5 text-[12px] font-semibold text-muted">
                      {title}
                    </div>
                    {list.map((m) => {
                      const p = pulls[m.name];
                      const selected = app.prefs.model === m.name;
                      const detail = p?.error
                        ? p.error
                        : p && !p.done
                          ? `Downloading… ${p.total ? Math.round((100 * (p.completed ?? 0)) / p.total) : 0}%`
                          : m.cloud || m.installed
                            ? m.description
                            : `Download, ${((m.size ?? 0) / 1e9).toFixed(1)} GB`;
                      return (
                        <button
                          key={m.name}
                          type="button"
                          onClick={() => pick(m)}
                          className={`flex w-full items-center gap-2 rounded-[9px] px-2.5 py-[7px] text-left ${selected ? "bg-blue-bg text-blue" : "hover:bg-active"}`}
                        >
                          <span className="flex min-w-0 flex-1 flex-col gap-px">
                            <span
                              className={`text-[13.5px] ${selected ? "font-medium" : ""}`}
                            >
                              {m.label || modelName(m.name)}
                            </span>
                            {detail && (
                              <span className="text-[12px] text-muted">
                                {detail}
                              </span>
                            )}
                          </span>
                          {selected && (
                            <Icon name="checkmark" size={11} weight="bold" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                ) : null,
              )}
            </div>
            <div className="mt-2 flex justify-end gap-2">
              <Pill onClick={() => setStep(0)}>Back</Pill>
              <Pill primary onClick={next}>
                Continue
              </Pill>
            </div>
          </>
        )}
        {step === 2 && (
          <>
            <h1 className="mt-2 text-[26px] font-semibold tracking-[-0.5px]">
              Use Ollama in your apps
            </h1>
            <p className="text-[15px] leading-normal text-text2">
              Connect the apps you already use to Ollama's models. You can do
              this later on the Apps page.
            </p>
            <div className="flex flex-col gap-2.5">
              <DesktopApps />
            </div>
            <div className="mt-2 flex justify-end gap-2">
              <Pill onClick={() => setStep(1)}>Back</Pill>
              <Pill primary onClick={finish}>
                Start using Ollama
              </Pill>
            </div>
          </>
        )}
        <div className="mt-3 flex justify-center gap-1.5">
          {Array.from({ length: steps }, (_, i) => (
            <span
              key={i}
              className={`size-1.5 rounded-full ${i === step ? "bg-ink" : "bg-active"}`}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
