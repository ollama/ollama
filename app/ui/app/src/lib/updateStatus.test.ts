import { describe, expect, it } from "vitest";
import { UpdateCheckResponse } from "@/gotypes";
import { describeUpdateCheck } from "./updateStatus";

function done(result: Partial<UpdateCheckResponse>) {
  return {
    status: "done" as const,
    result: new UpdateCheckResponse({
      currentVersion: "0.40.24",
      updateAvailable: false,
      updateDownloaded: false,
      ...result,
    }),
  };
}

describe("describeUpdateCheck", () => {
  it("shows nothing before or during a check", () => {
    expect(describeUpdateCheck({ status: "idle" }, true)).toBeNull();
    expect(describeUpdateCheck({ status: "checking" }, true)).toBeNull();
  });

  it("reports an up-to-date app", () => {
    expect(describeUpdateCheck(done({}), true)).toBe("Ollama is up to date.");
  });

  it("says a new version downloads in the background with auto-update on", () => {
    expect(
      describeUpdateCheck(
        done({ updateAvailable: true, updateVersion: "v0.41.0" }),
        true,
      ),
    ).toBe("Ollama v0.41.0 is available and is downloading in the background.");
  });

  it("points to the auto-update switch when it is off", () => {
    expect(
      describeUpdateCheck(
        done({ updateAvailable: true, updateVersion: "v0.41.0" }),
        false,
      ),
    ).toBe(
      "Ollama v0.41.0 is available. Turn on Auto-download updates to get it.",
    );
  });

  it("asks for a restart when an update is already downloaded", () => {
    expect(describeUpdateCheck(done({ updateDownloaded: true }), false)).toBe(
      "An update is ready. Restart Ollama to install it.",
    );
  });

  it("explains a failed check", () => {
    expect(
      describeUpdateCheck({ status: "error", message: "offline" }, true),
    ).toBe("Couldn't check for updates: offline");
  });
});
