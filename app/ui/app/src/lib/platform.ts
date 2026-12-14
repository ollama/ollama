export type OllamaPlatform = "darwin" | "windows" | "linux";

/**
 * Returns the platform reported by the desktop shell, or a browser fallback so
 * the same UI can be served directly by a browser during development.
 */
export function ollamaPlatform(): OllamaPlatform {
  if (typeof window !== "undefined" && window.OLLAMA_PLATFORM) {
    return window.OLLAMA_PLATFORM;
  }

  if (typeof navigator !== "undefined") {
    const platform = navigator.platform.toLowerCase();
    if (platform.includes("win")) return "windows";
    if (platform.includes("mac")) return "darwin";
    if (platform.includes("linux")) return "linux";
  }

  return "linux";
}

export function isWindowsPlatform(): boolean {
  return ollamaPlatform() === "windows";
}

export function isMacOSPlatform(): boolean {
  return ollamaPlatform() === "darwin";
}

export function isLinuxPlatform(): boolean {
  return ollamaPlatform() === "linux";
}
