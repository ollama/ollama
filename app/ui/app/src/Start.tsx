import { useStore } from "./store";

// What a new chat says above the message box.
export function Hello() {
  const name = useStore((s) => s.app?.user.firstName);
  return (
    <h1 className="m-0 mb-7 text-center text-[26px] font-semibold tracking-[-0.4px] text-ink">
      What can I do for you{name ? `, ${name}` : ""}?
    </h1>
  );
}
