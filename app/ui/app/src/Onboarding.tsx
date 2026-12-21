import { useEffect, useState, type ReactNode } from "react";
import { DesktopApps } from "./Apps";
import { call, computer } from "./bridge";
import {
  refreshAccount,
  refreshState,
  signIn,
  toast,
  useDownload,
  useKept,
  useStore,
} from "./store";
import { Icon, Mark, Pill, modelName } from "./ui";

// Onboarding is the first run, over the whole window, in three steps: what
// Ollama is, Ollama's cloud if the person wants it, and getting started
// with the model picked for this computer and, on a Mac, their apps.
export function Onboarding() {
  const app = useStore((s) => s.app);
  const account = useStore((s) => s.account);
  const [o] = useKept("ollama");
  const [models] = useKept("models");
  const [step, setStep] = useState(0);

  const picked = models?.models.find((m) => m.name === app?.prefs.model);
  const download = useDownload(picked);

  useEffect(() => {
    refreshAccount();
  }, []);

  if (!app) return null;
  // Without cloud there's nothing to sign in for, so that step goes.
  const steps =
    o?.cloud === false ? ["hello", "start"] : ["hello", "cloud", "start"];
  const at = steps[step];
  const finish = () =>
    call("onboarding.finish").then(refreshState).catch(toast);
  const next = () => (step + 1 < steps.length ? setStep(step + 1) : finish());
  const back = () => setStep(step - 1);
  const name = app.user.firstName;

  return (
    <div
      data-backdrop
      data-layer
      className="fixed inset-0 z-[80] grid place-items-center overflow-y-auto bg-page px-4 py-8"
    >
      <div
        key={at}
        className="flex w-[min(480px,100%)] animate-grow flex-col gap-3"
      >
        {at === "hello" && (
          <>
            <Mark size={48} />
            <h1 className="mt-2 text-[26px] font-semibold">
              {name ? `Welcome to Ollama, ${name}` : "Welcome to Ollama"}
            </h1>
            <div className="mt-2 flex flex-col gap-4">
              <Point icon="laptopcomputer" title="Private by default">
                Models run on your {computer}, so your chats and files stay on
                it.
              </Point>
              <Point icon="square.grid.2x2" title="Open models">
                Chat with the newest open models, and switch any time.
              </Point>
              {app.host.apps ? (
                <Point icon="square.on.square" title="Works with your apps">
                  Use Ollama's models in Claude and ChatGPT.
                </Point>
              ) : (
                <Point icon="globe" title="Search the web">
                  Look things up as you chat, with Ollama's cloud.
                </Point>
              )}
            </div>
            <Buttons>
              <Pill primary onClick={next}>
                Continue
              </Pill>
            </Buttons>
          </>
        )}
        {at === "cloud" && (
          <>
            <span className="-ml-1 grid h-10 items-center">
              <Icon name="cloud" size={40} />
            </span>
            <h1 className="mt-2 text-[26px] font-semibold">
              Add Ollama's cloud
            </h1>
            <p className="text-[15px] leading-normal text-text2">
              Larger models that don't fit on this {computer}, and web search.
              An account is free to start, and Ollama never keeps or trains on
              your messages. It's optional.
            </p>
            {account?.signedIn && (
              <p className="flex items-center gap-2 text-[14px] text-ink">
                <Icon name="checkmark" size={12} weight="semibold" />
                Signed in as {account.name}
              </p>
            )}
            <Buttons>
              <Pill onClick={back}>Back</Pill>
              <span className="flex-1" />
              {account?.signedIn ? (
                <Pill primary onClick={next}>
                  Continue
                </Pill>
              ) : (
                <>
                  <Pill onClick={next}>Not now</Pill>
                  <Pill onClick={() => signIn()}>Sign in</Pill>
                  <Pill primary onClick={() => signIn(true)}>
                    Create an account
                  </Pill>
                </>
              )}
            </Buttons>
          </>
        )}
        {at === "start" && (
          <>
            <Mark size={48} />
            <h1 className="mt-2 text-[26px] font-semibold">You're ready</h1>
            <p className="text-[15px] leading-normal text-text2">
              {picked &&
                `Ollama picked ${modelName(picked.name)} for this ${computer}. `}
              {download &&
                `The ${download} download starts with your first message. `}
              You can change the model any time below the message box.
            </p>
            {app.host.apps && (
              <>
                <div className="mt-3 text-[13px] text-muted">
                  Use Ollama in your apps too, now or later from Apps.
                </div>
                <div className="flex flex-col gap-2.5">
                  <DesktopApps />
                </div>
              </>
            )}
            <Buttons>
              <Pill onClick={back}>Back</Pill>
              <span className="flex-1" />
              <Pill primary onClick={finish}>
                Start using Ollama
              </Pill>
            </Buttons>
          </>
        )}
        <div className="mt-3 flex justify-center gap-1.5">
          {steps.map((s, i) => (
            <span
              key={s}
              className={`size-1.5 rounded-full ${i === step ? "bg-ink" : "bg-active"}`}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

// Point is one thing Ollama does, on the first step.
function Point({
  icon,
  title,
  children,
}: {
  icon: string;
  title: string;
  children: ReactNode;
}) {
  return (
    <div className="flex items-start gap-3.5">
      <span className="mt-0.5 grid w-6 shrink-0 place-items-center text-ink">
        <Icon name={icon} size={18} />
      </span>
      <div className="min-w-0">
        <div className="text-[15px] font-semibold">{title}</div>
        <div className="text-[14px] leading-[21px] text-text2">{children}</div>
      </div>
    </div>
  );
}

function Buttons({ children }: { children: ReactNode }) {
  return <div className="mt-4 flex justify-end gap-2">{children}</div>;
}
