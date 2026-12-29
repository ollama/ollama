import { useEffect, useState } from "react";
import { useUser } from "./useUser";
import { AUTHENTICATION_TIMEOUT_MS } from "@/lib/onboarding";

export function useAccountSignIn() {
  const account = useUser();
  const { isAuthenticated, refetchUser, fetchConnectUrl } = account;
  const [pending, setPending] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [signInError, setError] = useState<string>();

  useEffect(() => {
    if (!waiting) return;
    if (isAuthenticated) {
      setWaiting(false);
      return;
    }
    const check = () => void refetchUser({ cancelRefetch: false });
    const onFocus = () => {
      check();
      setWaiting(false);
    };
    const interval = window.setInterval(check, 5000);
    const timeout = window.setTimeout(
      () => setWaiting(false),
      AUTHENTICATION_TIMEOUT_MS,
    );
    window.addEventListener("focus", onFocus);
    return () => {
      window.clearInterval(interval);
      window.clearTimeout(timeout);
      window.removeEventListener("focus", onFocus);
    };
  }, [waiting, isAuthenticated, refetchUser]);

  async function signIn() {
    if (pending || waiting || isAuthenticated) return;
    setError(undefined);
    setPending(true);
    try {
      const result = await fetchConnectUrl();
      if (!result.data || result.error) throw new Error();
      window.open(result.data, "_blank");
      setWaiting(true);
    } catch {
      setError("Couldn’t open sign-in. Please try again.");
    } finally {
      setPending(false);
    }
  }

  return { ...account, signIn, signingIn: pending || waiting, signInError };
}
