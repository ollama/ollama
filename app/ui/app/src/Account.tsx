import { show, useStore } from "./store";
import { Avatar, Icon } from "./ui";

// Account is the foot of the rail: the person's picture, or their initial,
// while they're signed in to ollama.com, and a gear while they aren't. It
// opens Settings, where their account is. Until the app has heard who's
// signed in, it shows as if someone is, so it doesn't flicker.
export function Account({ active }: { active: boolean }) {
  const account = useStore((s) => s.account);
  const user = useStore((s) => s.app?.user);
  const signedIn = account?.signedIn ?? true;

  return (
    <button
      type="button"
      title="Settings"
      aria-label="Settings"
      aria-current={active}
      onClick={() => show("settings")}
      className={`relative grid size-11 place-items-center rounded-full transition-[background-color,color,transform] ${active ? "text-ink" : "text-text2 hover:bg-glass-hover"}`}
    >
      {signedIn ? (
        <Avatar
          src={account?.avatar}
          name={user?.firstName || user?.name || account?.name}
          size={36}
        />
      ) : (
        <Icon name="gearshape" size={21} />
      )}
    </button>
  );
}
