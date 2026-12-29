import { useEffect, useState, type ReactNode } from "react";
import { call } from "./bridge";
import {
  refreshAccount,
  refreshState,
  signIn,
  toast,
  useKept,
  useStore,
} from "./store";
import { Drawn } from "./icons";
import { Pill } from "./ui";

// Onboarding is the first run, over the whole window, in two steps: what
// Ollama is, and an account if the person wants one. A chat comes next, with
// a model picked for this computer, which downloads with their first message.
export function Onboarding() {
  const app = useStore((s) => s.app);
  const account = useStore((s) => s.account);
  const [o] = useKept("ollama");
  const [step, setStep] = useState(0);

  useEffect(() => {
    refreshAccount();
  }, []);

  if (!app) return null;
  // Without cloud there's nothing to sign in for, so that step goes.
  const steps = o?.cloud === false ? ["hello"] : ["hello", "account"];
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
            <img src="/ollama.svg" alt="" className="h-12 w-fit" />
            <h1 className="mt-2 text-[26px] font-semibold">
              {name ? `Welcome to Ollama, ${name}` : "Welcome to Ollama"}
            </h1>
            <div className="mt-2 flex flex-col gap-4">
              <Point icon="shield" title="Your data stays yours">
                Your prompt data is never logged or trained on.
              </Point>
              <Point icon="swap" title="Easily switch models">
                Swap between frontier models in one click.
              </Point>
              <Point icon="app.terminal" title="Connect your apps">
                Power your existing coding apps with open models.
              </Point>
            </div>
            <Buttons>
              <Pill primary onClick={next}>
                Continue
              </Pill>
            </Buttons>
          </>
        )}
        {at === "account" && (
          <>
            <h1 className="text-[26px] font-semibold">
              {account?.signedIn
                ? `Signed in as ${account.name}`
                : "Sign in or create account"}
            </h1>
            <p className="text-[15px] leading-normal text-text2">
              Run models too large for this computer on Ollama Cloud with zero
              data retention and access the web for real-time information.
            </p>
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
                  <Pill primary onClick={() => signIn(true)}>
                    Create account
                  </Pill>
                </>
              )}
            </Buttons>
            {/* Its room stays once they've signed in, so nothing moves. */}
            <p
              className={`text-right text-[14px] text-muted ${account?.signedIn ? "invisible" : ""}`}
            >
              Already have an account?{" "}
              <button
                type="button"
                onClick={() => signIn()}
                className="text-ink underline underline-offset-4"
              >
                Sign in
              </button>
            </p>
          </>
        )}
        {steps.length > 1 && (
          <div className="mt-3 flex justify-center gap-1.5">
            {steps.map((s, i) => (
              <span
                key={s}
                className={`size-1.5 rounded-full ${i === step ? "bg-ink" : "bg-active"}`}
              />
            ))}
          </div>
        )}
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
      <span className="mt-0.5 shrink-0 text-ink">
        <Drawn name={icon} size={26} />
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
