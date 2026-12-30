import type { Stats } from "./types";

// Durations are nanoseconds, or milliseconds in chats saved before they were
// precise. Prefer the exact value when both are present.
const duration = (nanos?: number, legacyMs?: number) =>
  nanos || (legacyMs ?? 0) * 1e6;

const formatSpeed = (tokens?: number, nanos?: number) => {
  if (!tokens || !nanos || tokens <= 0 || nanos <= 0) return "";
  const rate = (tokens * 1e9) / nanos;
  return Number.isFinite(rate) ? `${rate.toFixed(2)} tokens/s` : "";
};

export const formatDuration = (nanos?: number) => {
  if (!nanos || nanos <= 0) return "";
  const ms = nanos / 1e6;
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
};

export const replyRows = (
  model: string | undefined,
  stats: Stats,
): [string, string][] => {
  const count = (value?: number) =>
    value ? `${value.toLocaleString()} tokens` : "";
  const promptDuration = duration(stats.promptDuration, stats.promptTime);
  const replyDuration = duration(stats.replyDuration, stats.replyTime);
  const loadDuration = (stats.load ?? 0) * 1e6;
  const totalDuration = (stats.total ?? 0) * 1e6;
  return [
    ["Model", model ?? ""],
    ["Requests", stats.requests > 1 ? stats.requests.toLocaleString() : ""],
    ["Input", count(stats.prompt)],
    ["Cached", count(stats.cached)],
    ["Output", count(stats.reply)],
    [
      "Prompt eval rate",
      formatSpeed(
        Math.max(0, (stats.prompt ?? 0) - (stats.cached ?? 0)),
        promptDuration,
      ),
    ],
    ["Eval rate", formatSpeed(stats.reply, replyDuration)],
    ["Time to first token", formatDuration(stats.firstToken)],
    ["Load time", formatDuration(loadDuration)],
    ["Total time", formatDuration(totalDuration)],
    ["Stop reason", stats.reason ?? ""],
  ].filter(([, value]) => value) as [string, string][];
};

export const replyNote =
  "Rates use server evaluation time and exclude model loading. Prompt eval excludes cached tokens. Time to first token runs from sending the first request to receiving its first streamed chunk.";
