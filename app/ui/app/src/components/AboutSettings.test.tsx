import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { UpdateCheckResponse } from "@/gotypes";
import AboutSettings from "./AboutSettings";

const mocks = vi.hoisted(() => ({
  getAppVersion: vi.fn(),
  checkForUpdate: vi.fn(),
}));

vi.mock("@/api", () => ({
  getAppVersion: mocks.getAppVersion,
  checkForUpdate: mocks.checkForUpdate,
}));

vi.mock("@/components/Logo", () => ({ default: () => null }));

function text(renderer: ReactTestRenderer): string {
  return JSON.stringify(renderer.toJSON());
}

async function flush() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

describe("AboutSettings", () => {
  let renderer: ReactTestRenderer | undefined;

  beforeEach(() => {
    vi.clearAllMocks();
    mocks.getAppVersion.mockResolvedValue("0.40.24");
  });

  afterEach(() => {
    act(() => renderer?.unmount());
    renderer = undefined;
  });

  async function render(autoUpdateEnabled = true) {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    await act(async () => {
      renderer = create(
        <QueryClientProvider client={client}>
          <AboutSettings autoUpdateEnabled={autoUpdateEnabled} />
        </QueryClientProvider>,
      );
    });
    await flush();
    return renderer!;
  }

  async function clickCheck(r: ReactTestRenderer) {
    const button = r.root.findByProps({ type: "button" });
    await act(async () => {
      button.props.onClick();
    });
    await flush();
  }

  it("shows the app name and current version", async () => {
    const r = await render();
    expect(text(r)).toContain("Ollama");
    expect(text(r)).toContain("Version 0.40.24");
    expect(text(r)).toContain("Check for updates");
  });

  it("reports an available update after a check", async () => {
    mocks.checkForUpdate.mockResolvedValue(
      new UpdateCheckResponse({
        currentVersion: "0.40.24",
        updateAvailable: true,
        updateVersion: "v0.41.0",
        updateDownloaded: false,
      }),
    );
    const r = await render(false);
    await clickCheck(r);

    expect(mocks.checkForUpdate).toHaveBeenCalledOnce();
    expect(text(r)).toContain(
      "Ollama v0.41.0 is available. Turn on Auto-download updates to get it.",
    );
  });

  it("shows why a check failed", async () => {
    mocks.checkForUpdate.mockRejectedValue(
      new Error("unable to check for updates: update server returned 503"),
    );
    const r = await render();
    await clickCheck(r);

    expect(text(r)).toContain(
      "Couldn't check for updates: unable to check for updates: update server returned 503",
    );
  });
});
