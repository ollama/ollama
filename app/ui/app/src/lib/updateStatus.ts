import type { UpdateCheckResponse } from "@/gotypes";

export type UpdateCheckState =
  | { status: "idle" }
  | { status: "checking" }
  | { status: "done"; result: UpdateCheckResponse }
  | { status: "error"; message: string };

// The message shown under the Check for updates button, or null before a check.
export function describeUpdateCheck(
  state: UpdateCheckState,
  autoUpdateEnabled: boolean,
): string | null {
  switch (state.status) {
    case "idle":
    case "checking":
      return null;
    case "error":
      return `Couldn't check for updates: ${state.message}`;
    case "done": {
      const { result } = state;
      if (result.updateDownloaded) {
        return "An update is ready. Restart Ollama to install it.";
      }
      if (!result.updateAvailable) {
        return "Ollama is up to date.";
      }
      const name = result.updateVersion
        ? `Ollama ${result.updateVersion}`
        : "A new version";
      return autoUpdateEnabled
        ? `${name} is available and is downloading in the background.`
        : `${name} is available. Turn on Auto-download updates to get it.`;
    }
  }
}
