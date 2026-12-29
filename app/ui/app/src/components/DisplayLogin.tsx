import type { ErrorEvent } from "@/gotypes";
import { Display, type DisplayAction } from "@/components/ui/display";
import { useAccountSignIn } from "@/hooks/useAccountSignIn";

interface DisplayLoginProps {
  error: ErrorEvent | null;
  className?: string;
  onDismiss?: () => void;
  message?: string;
}

export const DisplayLogin = ({
  error,
  className,
  onDismiss,
  message,
}: DisplayLoginProps) => {
  const { signIn, signingIn, signInError, isAuthenticated } =
    useAccountSignIn();
  if (!error || error.code !== "cloud_unauthorized" || isAuthenticated)
    return null;

  const action: DisplayAction = {
    label: "Sign In",
    onClick: signIn,
    disabled: signingIn,
    loading: signingIn,
  };

  return (
    <Display
      message={
        signInError || message || "Cloud models require an Ollama account"
      }
      action={action}
      className={className}
      onDismiss={onDismiss}
    />
  );
};
