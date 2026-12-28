import type { ModelDetails, ReasoningOptions, ReasoningValue } from "@/api";

export function reasoningChoices(
  name: string,
  details?: ModelDetails,
  recommendation?: ReasoningOptions,
): ReasoningOptions | undefined {
  const descriptor = details?.thinking ?? recommendation;
  const values = descriptor?.values?.filter(
    (v) => typeof v === "boolean" || (typeof v === "string" && v.length > 0),
  );
  if (values?.length && descriptor) {
    return {
      values:
        values.length === 2 && values.includes(true) && values.includes(false)
          ? [false, true]
          : values,
      default: values.includes(descriptor.default)
        ? descriptor.default
        : values[0],
    };
  }
  // Older manifests may only advertise the thinking capability.
  if (/^gpt-oss([:-]|$)/i.test(name))
    return { values: ["low", "medium", "high"], default: "medium" };
  if (/^deepseek-v3\.1/i.test(name))
    return { values: [false, true], default: false };
  if (details?.capabilities?.includes("thinking"))
    return { values: [false, true], default: true };
}

export function reasoningValue(
  options: ReasoningOptions | undefined,
  level: string,
  enabled: boolean,
  saved?: ReasoningValue,
): ReasoningValue | undefined {
  if (!options) return;
  if (saved !== undefined && options.values.includes(saved)) return saved;
  if (level === "boolean" && options.values.includes(enabled)) return enabled;
  if (level && level !== "none" && options.values.includes(level)) return level;
  if (!level || level === "none") {
    if (enabled && options.values.includes(true)) return true;
  }
  return options.default;
}

export function reasoningLabel(value: ReasoningValue) {
  if (typeof value === "boolean") return value ? "On" : "Off";
  return value[0].toUpperCase() + value.slice(1);
}
