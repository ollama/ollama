import { Transition } from "@headlessui/react";
import { useMemo } from "react";
import { ArrowUturnLeftIcon } from "@heroicons/react/24/outline";
import { Slider } from "@/components/ui/slider";
import { ReasoningButtons, type ReasoningControl } from "./ThinkButton";
import type { ModelSettings } from "@/hooks/useModelPreferences";
import { useQuery } from "@tanstack/react-query";
import {
  getInferenceCompute,
  type ModelDetails,
  type ProjectPreview,
} from "@/api";
import type { Message } from "@/gotypes";
import { useChatRun } from "@/hooks/useChats";
import { useRunningModel } from "@/hooks/useRunningModel";
import { useComposerMenu } from "@/hooks/useComposerMenu";
import {
  createContextEstimator,
  contextLimit,
  contextOptions,
  contextSummary,
  type Draft,
} from "@/lib/contextUsage";

const number = new Intl.NumberFormat("en-US");
function ResetSetting({
  name,
  onReset,
}: {
  name: string;
  onReset: () => void;
}) {
  const title = "Use default " + name;
  return (
    <button
      type="button"
      className="flex items-center gap-1 rounded px-1 py-0.5 text-xs font-medium text-neutral-500 hover:bg-neutral-500/10 hover:text-neutral-950 dark:text-neutral-400 dark:hover:text-white"
      title={title}
      aria-label={title}
      onClick={onReset}
    >
      <ArrowUturnLeftIcon className="size-3" /> Reset
    </button>
  );
}

export function ContextMeter({
  preferences,
  reasoning,
  chatId,
  history,
  draft,
  vision,
  model,
  details,
  remote,
  configured,
  skillBytes = 0,
  project,
  recommended,
  editIndex,
}: {
  preferences: ModelSettings;
  reasoning?: ReasoningControl;
  chatId: string;
  history: Message[];
  draft: Draft;
  vision: boolean;
  model: string;
  details?: ModelDetails;
  remote: boolean;
  configured?: number;
  skillBytes?: number;
  project?: ProjectPreview;
  recommended?: number;
  editIndex?: number;
}) {
  const { dropdownRef, isOpen, setIsOpen, menuProps } = useComposerMenu();
  const run = useChatRun(chatId);
  const { data: active } = useRunningModel(model, isOpen && !remote);
  const { data: compute } = useQuery({
    queryKey: ["inferenceCompute"],
    queryFn: getInferenceCompute,
    enabled:
      !remote &&
      !preferences.values.contextLength &&
      !configured &&
      !details?.contextLimit,
    staleTime: 60000,
  });
  const field = remote ? "historyLimit" : "contextLength";
  const override = preferences.values[field];
  const maximum = remote
    ? contextLimit(
        undefined,
        details?.contextLimit || recommended,
        details?.maximum,
      )
    : details?.maximum;
  const limit = contextLimit(
    remote ? undefined : active?.context_length,
    remote
      ? maximum
      : details?.contextLimit || configured || compute?.defaultContextLength,
    maximum,
    override,
  );
  const steps = contextOptions(maximum);
  const editable = (!remote || !!maximum) && steps.length > 1;
  const setLimit = (next?: number) =>
    preferences.update({
      [field]: remote && next === maximum ? undefined : next,
    });
  const estimate = useMemo(
    () =>
      createContextEstimator(history, vision, details?.architecture, editIndex),
    [history, vision, details?.architecture, editIndex],
  );
  const usage = estimate(draft);
  if (!model) return null;
  const last = history[history.length - 1];
  const metrics = last?.role === "assistant" && last.promptTokens ? last : run;
  const measured =
    !!metrics?.promptTokens &&
    metrics.model === model &&
    editIndex === undefined;
  const skillTokens = Math.ceil(skillBytes / 4);
  const listingTokens = project?.entries
    ? Math.ceil(
        JSON.stringify({
          name: project.name,
          entries: project.entries,
          truncated: project.truncated,
        }).length / 4,
      ) + 8
    : 0;
  const { total, approximate, other, overestimate } = contextSummary(
    usage,
    listingTokens,
    skillTokens,
    measured ? metrics.promptTokens! + (metrics.outputTokens ?? 0) : undefined,
  );
  const percent = limit ? (100 * total) / limit : undefined;
  const display =
    percent === undefined
      ? "—"
      : percent > 100
        ? ">100%"
        : (percent > 0 && percent < 1 ? "<1" : Math.floor(percent)) + "%";
  const label =
    "Context · " +
    (percent === undefined
      ? number.format(total) + " tokens"
      : display + " used");
  const rows = [
    ["Messages", usage.messages],
    ["Reasoning", usage.reasoning],
    ["Tools and project files", usage.tools + listingTokens],
    ["Images (" + usage.imageCount + ")", usage.images],
    ["Attached files (" + usage.fileCount + ")", usage.files],
    ["Draft", usage.draft],
    ["Skill instructions", skillTokens],
    ["Other context", other],
  ] as const;
  return (
    <div ref={dropdownRef} className="relative shrink-0">
      <button
        type="button"
        className={`flex h-9 gap-1 items-center px-1 rounded-lg hover:bg-neutral-500/10 text-xs tabular-nums ${(percent ?? 0) >= 90 ? "text-amber-600 dark:text-amber-400" : "text-neutral-500 dark:text-neutral-400"}`}
        title={label + " · Context and reasoning settings"}
        aria-label={label}
        aria-expanded={isOpen}
        onClick={() => setIsOpen(!isOpen)}
      >
        <svg
          aria-hidden="true"
          viewBox="0 0 20 20"
          className="meter-indicator size-4 -rotate-90"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.6"
        >
          <circle cx="10" cy="10" r="8" opacity=".3" />
          <circle
            cx="10"
            cy="10"
            r="8"
            pathLength="100"
            strokeDasharray={Math.min(100, percent ?? 0) + " 100"}
          />
        </svg>
        <span>{display}</span>
      </button>
      <Transition
        {...menuProps}
        aria-label="Context usage"
        className="composer-menu absolute z-50 w-[21rem] overflow-y-auto rounded-xl border border-neutral-200 bg-white px-4 py-3.5 text-sm text-neutral-800 shadow-lg dark:border-white/10 dark:bg-neutral-800 dark:text-neutral-100"
      >
        <div className="flex items-center justify-between font-semibold">
          <h3>{remote ? "Cloud history budget" : "Context window"}</h3>
          <span className="tabular-nums">{display}</span>
        </div>
        <div className="mt-0.5 flex min-h-5 items-center justify-between gap-2 text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
          <span>
            {approximate && total > 0 ? "≈ " : ""}
            {number.format(total)}
            {limit ? " / " + number.format(limit) : ""} tokens
          </span>
          {override && (
            <ResetSetting name="context length" onReset={() => setLimit()} />
          )}
        </div>
        {limit && !editable && (
          <progress
            aria-label="Context used"
            className="context-progress mt-2 block h-1.5 w-full"
            max={limit}
            value={Math.min(total, limit)}
          />
        )}
        {editable && (
          <Slider
            className="mt-2"
            label={
              remote ? "History sent to Cloud" : "Context length for this model"
            }
            value={limit}
            disabled={!preferences.ready}
            options={steps}
            onChange={setLimit}
          />
        )}
        {remote && (
          <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
            {editable
              ? "Estimated limit. Keeps the current turn intact."
              : "Ollama Cloud manages this context window."}
          </p>
        )}
        {reasoning && (
          <div className="mt-3">
            <div className="mb-1.5 flex min-h-5 items-center justify-between">
              <h4 className="text-[13px] font-medium">Reasoning</h4>
              {reasoning.customized && (
                <ResetSetting
                  name="reasoning"
                  onReset={() => reasoning.onChange()}
                />
              )}
            </div>
            <ReasoningButtons control={reasoning} />
          </div>
        )}
        {(editable || reasoning) && (
          <p
            className="mt-2 truncate text-xs text-neutral-500 dark:text-neutral-400"
            title={model}
            role="status"
          >
            {preferences.saving
              ? "Saving…"
              : (override || reasoning?.customized
                  ? "Saved for "
                  : "Applies to ") + model}
          </p>
        )}
        {!remote &&
          !!active?.context_length &&
          active.context_length !== limit && (
            <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
              {number.format(active.context_length)} loaded · Changes on next
              send.
            </p>
          )}
        {(percent ?? 0) >= 90 && (
          <p className="text-xs text-amber-600 dark:text-amber-400 mt-1">
            Earlier messages may be left out. Start a new chat or remove
            attachments.
          </p>
        )}
        {measured && (
          <p className="text-xs mt-2">
            Last request · {number.format(metrics.promptTokens!)} input +{" "}
            {number.format(metrics.outputTokens ?? 0)} output
          </p>
        )}
        {total > 0 && (
          <>
            <h4 className="text-xs mt-3 mb-2 text-neutral-500 dark:text-neutral-400">
              Estimated by source
            </h4>
            <dl className="space-y-1.5 text-[13px]">
              {rows
                .filter(([, value]) => value > 0)
                .map(([name, value]) => (
                  <div key={name} className="flex justify-between">
                    <dt>{name}</dt>
                    <dd className="tabular-nums">{number.format(value)}</dd>
                  </div>
                ))}
            </dl>
          </>
        )}
        {usage.audioCount > 0 && (
          <p className="mt-2 text-xs">
            Audio ({usage.audioCount}) · counted by the model after sending. No
            per-file estimate.
          </p>
        )}
        {total > 0 && (
          <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
            {other > 0
              ? "Other context is the difference between the model’s count and these estimates. It can include formatting and instructions."
              : overestimate
                ? "Estimates exceed the reported total. The model may have trimmed earlier content."
                : "Actual usage varies with the model, images and truncation."}
          </p>
        )}
        {!limit && (
          <p className="mt-2 text-xs">
            No context limit reported by this model.
          </p>
        )}
      </Transition>
    </div>
  );
}
