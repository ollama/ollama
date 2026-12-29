export function formatModelSize(bytes: number): string {
  const units: Array<[number, string]> = [
    [1e12, "TB"],
    [1e9, "GB"],
    [1e6, "MB"],
    [1e3, "KB"],
  ];

  for (const [threshold, unit] of units) {
    if (bytes >= threshold) {
      const value = bytes / threshold;
      if (value >= 10) {
        return `${Math.trunc(value)} ${unit}`;
      }
      const rounded = Math.round(value * 10) / 10;
      if (rounded >= 10 || Number.isInteger(rounded)) {
        return `${Math.trunc(rounded)} ${unit}`;
      }
      return `${rounded.toFixed(1)} ${unit}`;
    }
  }

  return `${Math.trunc(bytes)} B`;
}
