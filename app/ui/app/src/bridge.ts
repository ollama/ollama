import type { Event } from "./types";

// The bridge to Go. call runs an operation in Go (app/ui/ui.go's Handle)
// and resolves with its result; on hears Go's events. There's no server: on
// macOS the page posts to a WKScriptMessageHandlerWithReply, whose promise
// Go answers, and Go sends events with callAsyncJavaScript. On Windows the
// page posts to WebView2, and Go posts replies and events back. Linux's
// WebKitGTK works as the Mac's does. In a plain
// browser, during `npm run dev`, src/dev/fake.ts plays Go.

declare global {
  interface Window {
    webkit?: {
      messageHandlers?: {
        ollama?: { postMessage(message: unknown): Promise<unknown> };
      };
    };
    chrome?: {
      webview?: {
        postMessage(message: unknown): void;
        addEventListener(
          type: "message",
          listener: (e: { data: unknown }) => void,
        ): void;
      };
    };
    ollama?: { event(e: Event): void };
  }
}

// The window is a WKWebView on a Mac, WebView2 on Windows and WebKitGTK on
// Linux. During `npm run dev`, ?windows or ?linux in the address plays one.
const plays = (name: string) =>
  import.meta.env.DEV && new URLSearchParams(location.search).has(name);
export const windows = !!window.chrome?.webview || plays("windows");
export const linux =
  (!!window.webkit?.messageHandlers?.ollama &&
    /Linux/.test(globalThis.navigator?.userAgent ?? "")) ||
  plays("linux");
export const mac = !windows && !linux;
// pc is Windows and Linux, where the page is under a native title bar and
// the keys are Ctrl's. A Mac runs it under the window's buttons.
export const pc = !mac;
document.documentElement.dataset.platform = windows
  ? "windows"
  : linux
    ? "linux"
    : "mac";

// computer is what the person calls the computer this runs on.
export const computer = windows ? "PC" : mac ? "Mac" : "computer";

// files is what the person calls the computer's file manager.
export const files = windows
  ? "File Explorer"
  : mac
    ? "Finder"
    : "your file manager";

type Send = (op: string, args: object) => Promise<unknown>;

const listeners = new Set<(e: Event) => void>();

function emit(e: Event) {
  for (const listener of listeners) listener(e);
}

// connect picks how this page reaches Go.
function connect(): Promise<Send> {
  const webkit = window.webkit?.messageHandlers?.ollama;
  if (webkit) {
    window.ollama = { event: emit };
    return Promise.resolve((op, args) => webkit.postMessage({ op, args }));
  }
  const webview = window.chrome?.webview;
  if (webview) {
    const pending = new Map<
      number,
      { resolve(v: unknown): void; reject(e: Error): void }
    >();
    let next = 0;
    webview.addEventListener("message", ({ data }) => {
      const m = data as {
        id?: number;
        result?: unknown;
        error?: string;
        event?: Event;
      };
      if (m.event) return emit(m.event);
      const p = m.id !== undefined ? pending.get(m.id) : undefined;
      if (!p) return;
      pending.delete(m.id!);
      if (m.error) p.reject(new Error(m.error));
      else p.resolve(m.result ?? null);
    });
    return Promise.resolve(
      (op, args) =>
        new Promise((resolve, reject) => {
          const id = ++next;
          pending.set(id, { resolve, reject });
          webview.postMessage({ id, op, args });
        }),
    );
  }
  if (import.meta.env.DEV) {
    return import("./dev/fake").then((m) => m.fake(emit));
  }
  return Promise.reject(new Error("This page runs inside the Ollama app."));
}

const send = connect();

// call runs an operation in Go.
export async function call<T = unknown>(
  op: string,
  args: object = {},
): Promise<T> {
  return (await send)(op, args) as Promise<T>;
}

// on hears every event Go sends, until the returned function is called.
export function on(listener: (e: Event) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

// The page's errors go to the app's log, where they're seen with Go's.
for (const type of ["error", "unhandledrejection"] as const) {
  window.addEventListener(type, (e) => {
    const reason =
      e instanceof ErrorEvent
        ? e.message
        : String((e as PromiseRejectionEvent).reason);
    call("page.log", { text: `${type}: ${reason}` }).catch(() => {});
  });
}
