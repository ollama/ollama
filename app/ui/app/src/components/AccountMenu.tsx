import { useState } from "react";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { CloudUsage, CloudUsageDialog } from "./CloudUsage";
import { Confirmation } from "./ui/confirmation";
import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import {
  ArrowRightStartOnRectangleIcon,
  ArrowUpRightIcon,
  ChartBarIcon,
  ChevronUpDownIcon,
  SparklesIcon,
  UserCircleIcon,
} from "@heroicons/react/24/outline";
import { useAccountSignIn } from "@/hooks/useAccountSignIn";
import { OLLAMA_DOT_COM } from "@/lib/config";

export function AccountMenu() {
  const {
    user,
    isLoading,
    isError,
    refetchUser,
    signIn,
    signingIn,
    signInError,
    disconnectUser,
  } = useAccountSignIn();
  const [showUsage, setShowUsage] = useState(false);
  const { isKnown, cloudDisabled } = useCloudStatus();
  const [confirmSignOut, setConfirmSignOut] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [error, setError] = useState<string>();
  const [failedAvatar, setFailedAvatar] = useState<string>();

  const signOut = async () => {
    setError(undefined);
    setConfirmSignOut(false);
    setDisconnecting(true);
    try {
      await disconnectUser();
      window.location.reload();
    } catch {
      setDisconnecting(false);
      setError("Couldn’t sign out. Please try again.");
    }
  };

  return (
    <div className="sidebar-account mx-3 border-t border-neutral-200 py-2 dark:border-white/10">
      {showUsage && <CloudUsageDialog onClose={() => setShowUsage(false)} />}
      {confirmSignOut && (
        <Confirmation
          title="Sign out of Ollama?"
          accept="Sign out"
          destructive
          onConfirm={signOut}
          onCancel={() => setConfirmSignOut(false)}
        >
          <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-300">
            You’ll need to sign in again to use cloud models and web search.
            This window will reload.
          </p>
        </Confirmation>
      )}
      {error || signInError ? (
        <p
          role="alert"
          className="px-2 py-1 text-xs text-red-600 dark:text-red-400"
        >
          {error || signInError}
        </p>
      ) : null}
      {user?.name && !disconnecting ? (
        <Menu>
          <MenuButton
            className="sidebar-item min-h-14 text-left"
            aria-label={`Account for ${user.name}`}
          >
            {user.avatarurl && user.avatarurl !== failedAvatar ? (
              <img
                src={user.avatarurl}
                alt=""
                className="size-8 shrink-0 rounded-full bg-white"
                onError={() => setFailedAvatar(user.avatarurl)}
              />
            ) : (
              <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-neutral-200 font-semibold uppercase dark:bg-neutral-700">
                {user.name[0]}
              </span>
            )}
            <span className="min-w-0 flex-1">
              <span className="block truncate font-medium">{user.name}</span>
              <span className="block truncate text-xs capitalize text-neutral-500 dark:text-neutral-400">
                {user.plan ? `${user.plan} plan` : "Ollama account"}
              </span>
            </span>
            <ChevronUpDownIcon className="size-4 shrink-0" />
          </MenuButton>
          <MenuItems
            anchor="top start"
            transition
            modal={false}
            className="action-menu w-72 [--anchor-gap:8px]"
          >
            <div className="mb-1 border-b border-neutral-200 px-2 py-2 dark:border-white/10">
              <div className="truncate font-medium">{user.name}</div>
              <div
                className="truncate text-xs text-neutral-500 dark:text-neutral-400"
                title={user.email}
              >
                {user.email}
              </div>
              <CloudUsage />
            </div>
            {isKnown && !cloudDisabled && (
              <MenuItem>
                <button onClick={() => setShowUsage(true)}>
                  <ChartBarIcon />
                  Cloud usage
                </button>
              </MenuItem>
            )}
            {user.plan === "free" && (
              <MenuItem>
                <button
                  onClick={() =>
                    window.open(`${OLLAMA_DOT_COM}/upgrade`, "_blank")
                  }
                >
                  <SparklesIcon />
                  Upgrade
                </button>
              </MenuItem>
            )}
            <MenuItem>
              <button
                onClick={() =>
                  window.open(`${OLLAMA_DOT_COM}/settings`, "_blank")
                }
              >
                <ArrowUpRightIcon />
                Manage account
              </button>
            </MenuItem>
            <MenuItem>
              <button onClick={() => setConfirmSignOut(true)}>
                <ArrowRightStartOnRectangleIcon />
                Sign out…
              </button>
            </MenuItem>
          </MenuItems>
        </Menu>
      ) : (
        <button
          className="sidebar-item min-h-14"
          disabled={isLoading || disconnecting || signingIn}
          onClick={isError ? () => void refetchUser() : signIn}
        >
          <UserCircleIcon className="size-7 shrink-0" />
          {disconnecting
            ? "Signing out…"
            : signingIn
              ? "Waiting for sign-in…"
              : isLoading
                ? "Loading account…"
                : isError
                  ? "Retry account"
                  : "Sign in to Ollama"}
        </button>
      )}
    </div>
  );
}
