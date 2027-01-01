import { after } from "node:test";
import { createServer } from "vite";

// Load the page's modules in Node with a stand-in for the native window.
export async function loadPage(postMessage = async () => null) {
  const nothing = () => {};
  Object.assign(globalThis, {
    window: globalThis,
    webkit: { messageHandlers: { ollama: { postMessage } } },
    addEventListener: nothing,
    location: { search: "" },
    document: {
      compatMode: "CSS1Compat",
      documentElement: { dataset: {} },
      getElementById: () => null,
    },
    localStorage: { getItem: () => null, setItem: nothing },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    devicePixelRatio: 1,
    matchMedia: () => ({ matches: true, addEventListener: nothing }),
    CSS: { supports: () => false },
  });

  const vite = await createServer({
    configFile: false,
    logLevel: "error",
    appType: "custom",
    server: { middlewareMode: true, hmr: false, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
    plugins: [
      {
        name: "stub-native-icons",
        load(id) {
          if (id.endsWith("/src/icons.tsx"))
            return "export const Icon = () => null";
        },
      },
    ],
  });
  after(() => vite.close());
  return vite;
}
