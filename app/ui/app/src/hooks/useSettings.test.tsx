import { useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import { expect, it, vi } from "vitest";
import { updateSettings } from "@/api";
import { Settings } from "@/gotypes";
import { useSettings } from "./useSettings";

vi.mock("@/api", () => ({ getSettings: vi.fn(), updateSettings: vi.fn() }));

it("serializes HarmonyOS settings across hooks without re-entering a pending effect", async () => {
  vi.stubGlobal("window", { OLLAMA_PLATFORM: "harmonyos" });
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  const initial = new Settings({ LastHomeView: "", SelectedModel: "", SidebarOpen: true });
  client.setQueryData(["settings"], { settings: initial });
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  vi.mocked(updateSettings).mockImplementation(async (settings) => {
    await pending;
    return { settings };
  });
  let writes = 0;
  let select!: ReturnType<typeof useSettings>["setSettings"];
  function Probe() {
    const { settingsData, setSettings } = useSettings();
    select = useSettings().setSettings;
    useEffect(() => {
      if (settingsData?.LastHomeView !== "chat" && ++writes < 5) {
        void setSettings({ LastHomeView: "chat" });
      }
    }, [settingsData, setSettings]);
    return null;
  }
  const render = () => <QueryClientProvider client={client}><Probe /></QueryClientProvider>;
  let tree: ReactTestRenderer | undefined;
  try {
    await act(async () => { tree = create(render()); });
    await act(async () => tree!.update(render()));
    let selection!: Promise<void>;
    await act(async () => { selection = select({ SelectedModel: "qwen4:35b" }); });
    expect(writes).toBe(1);
    expect(updateSettings).toHaveBeenCalledTimes(1);
    await act(async () => {
      release();
      await selection;
      await select({ SelectedModel: "qwen4:35b" });
    });
    expect(updateSettings).toHaveBeenCalledTimes(2);
    expect(client.getQueryData(["settings"])).toMatchObject({
      settings: { SelectedModel: "qwen4:35b", LastHomeView: "chat", SidebarOpen: true },
    });
  } finally {
    release();
    await act(async () => tree?.unmount());
    client.clear();
    vi.unstubAllGlobals();
  }
});
