const units = ["B", "KB", "MB", "GB", "TB", "PB"];

// Match the decimal download sizes shown on ollama.com.
export function formatBytes(bytes: number, scale = bytes) {
  const i = Math.max(
    0,
    Math.min(units.length - 1, Math.floor(Math.log10(Math.max(1, scale)) / 3)),
  );
  const count = bytes / 1000 ** i;
  return (
    count.toFixed(i >= 3 || (i > 0 && count > 0 && count < 10) ? 1 : 0) +
    " " +
    units[i]
  );
}
