import type { ImageData, NativeCallback } from "@/types/webview";
import type { ProjectPreview } from "@/api";

function picker<T, Args extends unknown[] = []>(
  open: (...args: Args) => void | Promise<void>,
  register: (done?: NativeCallback<T>) => void,
) {
  let pending = false;
  return (...args: Args) =>
    new Promise<T | null>((resolve, reject) => {
      if (pending) {
        resolve(null);
        return;
      }
      pending = true;
      const finish: NativeCallback<T> = (value) => {
        if (!pending) return;
        pending = false;
        register();
        if (value && typeof value === "object" && "error" in value) {
          reject(new Error(String(value.error)));
        } else {
          resolve(value as T | null);
        }
      };
      register(finish);
      Promise.resolve()
        // The native bridge checks arity. Passing open to then would send [null].
        .then(() => open(...args))
        .catch(() =>
          finish({ error: "Couldn’t open the file chooser. Try again." }),
        );
    });
}

export function connectPickers(host: Window) {
  const api = host.webview ?? {};
  if (host.selectMedia) {
    api.selectMedia = picker<ImageData, ["image" | "audio" | "media"]>(
      host.selectMedia,
      (done) => {
        host.__selectMediaCallback = done;
      },
    );
  }
  if (host.saveSpeech) {
    api.saveSpeech = picker<boolean, [string]>(host.saveSpeech, (done) => {
      host.__saveSpeechCallback = done;
    });
  }
  if (host.selectFiles) {
    const select = picker<ImageData[]>(host.selectFiles, (done) => {
      host.__selectFilesCallback = done;
    });
    api.selectMultipleFiles = select;
    api.selectFile = async () => (await select())?.[0] ?? null;
  }
  if (host.selectModelsDirectory) {
    api.selectModelsDirectory = picker<string>(
      host.selectModelsDirectory,
      (done) => {
        host.__selectModelsDirectoryCallback = done;
      },
    );
  }
  if (host.selectWorkingDirectory) {
    api.selectWorkingDirectory = picker<ProjectPreview & { id: string }>(
      host.selectWorkingDirectory,
      (done) => {
        host.__selectWorkingDirectoryCallback = done;
      },
    );
  }
  if (Object.keys(api).length) host.webview = api;
}

export function installNativeBridge() {
  connectPickers(window);

  if (window.ready) {
    const ready = () => setTimeout(() => void window.ready?.(), 100);
    if (document.readyState === "complete") ready();
    else window.addEventListener("load", ready, { once: true });
  }
  if (window.resize) {
    window.addEventListener("resize", () =>
      window.resize?.(window.innerWidth, window.innerHeight),
    );
  }

  if (window.OLLAMA_PLATFORM) {
    document.addEventListener("keydown", (event) => {
      const { key, ctrlKey, metaKey, altKey, shiftKey, target } = event;
      const editable =
        target instanceof Element &&
        target.closest("input, textarea, [contenteditable], select");
      const arrow = key === "ArrowLeft" || key === "ArrowRight";
      const refresh =
        key === "F5" ||
        ((ctrlKey || metaKey) && shiftKey && key.toLowerCase() === "r");
      if (
        refresh ||
        (!editable &&
          (key === "Backspace" || (arrow && (ctrlKey || metaKey || altKey))))
      ) {
        event.preventDefault();
      }
    });
    document.addEventListener("mousedown", (event) => {
      if (event.button === 3 || event.button === 4) event.preventDefault();
    });
  }

  for (const name of ["dragover", "drop"]) {
    document.addEventListener(name, (event) => event.preventDefault());
  }

  if (window.setContextMenuItems) {
    let pending: ((selected: string | null) => void) | undefined;
    window.handleContextMenuResult = (selected) => {
      pending?.(selected);
      pending = undefined;
    };
    document.addEventListener(
      "contextmenu",
      (event) => {
        window.handleContextMenuResult?.(null);
        window.setContextMenuItems?.([]);
        if (
          !(
            event.target instanceof Element &&
            event.target.closest(".allow-context-menu")
          )
        ) {
          event.preventDefault();
        }
      },
      true,
    );
    window.menu = (items) =>
      new Promise((resolve) => {
        pending = resolve;
        window.setContextMenuItems?.(items);
      });
  }
}
