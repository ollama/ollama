import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  CircleStackIcon,
  ChevronDownIcon,
  StopIcon,
} from "@heroicons/react/24/outline";
import type { Model } from "@/gotypes";
import { useModelCapabilities } from "@/hooks/useModelCapabilities";
import { ModelSelect } from "@/components/models/Controls";
import { formatBytes } from "@/lib/formatBytes";
import {
  studioTasks,
  mediaFor,
  runStudio,
  type StudioTask,
  type StudioInput,
  type StudioDraft,
  imagePrompts,
  imageLabels,
  draftForModel,
} from "@/lib/studio";
import { ModelLoading } from "@/components/ModelLoading";
import { isAudioFile } from "@/utils/fileValidation";
import { MediaInput } from "./MediaInput";
import { StudioOutput } from "./StudioOutput";

const languages = {
  "": "Original language",
  fr: "French",
  en: "English",
  de: "German",
  es: "Spanish",
  it: "Italian",
  pt: "Portuguese",
  nl: "Dutch",
  ja: "Japanese",
  ko: "Korean",
  zh: "Chinese",
  ar: "Arabic",
  ru: "Russian",
};
export function StudioTool({
  task,
  model,
  choices,
  onSelect,
  draft,
  onChange,
}: {
  task: StudioTask;
  model: Model;
  choices: Model[];
  onSelect: (name: string) => void;
  draft?: StudioDraft;
  onChange: (draft: StudioDraft) => void;
}) {
  const current = draftForModel(task, model, draft);
  return (
    <>
      <div className="mb-4 flex items-center justify-between gap-3">
        <label className="relative min-w-0 flex items-center gap-2 rounded-lg hover:bg-neutral-500/10">
          <CircleStackIcon className="absolute left-1.5 pointer-events-none size-4 model-muted" />
          <select
            className="min-w-0 max-w-full [field-sizing:content] cursor-pointer appearance-none rounded-lg py-2 pl-7 pr-7 bg-transparent truncate font-medium"
            aria-label="Studio model"
            value={model.model}
            onChange={(event) => onSelect(event.target.value)}
          >
            {choices.map((m) => (
              <option key={m.model} value={m.model}>
                {m.model}
              </option>
            ))}
          </select>
          <ChevronDownIcon className="absolute right-2 size-3.5 pointer-events-none" />
        </label>
        <span className="model-muted shrink-0 text-[13px]">
          Local{model.size ? " · " + formatBytes(model.size) : ""}
        </span>
      </div>

      <StudioForm
        key={model.model + model.digest}
        task={task}
        model={model}
        draft={current}
        change={(patch) => onChange({ ...current, ...patch })}
      />
    </>
  );
}

function StudioForm({
  task,
  model,
  draft,
  change,
}: {
  task: StudioTask;
  model: Model;
  draft: StudioDraft;
  change: (patch: Partial<StudioDraft>) => void;
}) {
  const client = useQueryClient();
  const active = useRef<AbortController | null>(null);
  const output = useRef<HTMLDivElement>(null);
  const reveal = useRef(false);
  const [startedAt, setStartedAt] = useState(0);
  const [importing, setImporting] = useState(false);
  const busy = startedAt > 0;
  const mediaProps = { disabled: busy || importing, onLoading: setImporting };
  const { first, second, question, labels, language, voice, result } = draft;
  const [error, setError] = useState("");
  useLayoutEffect(() => {
    if (!(result || error) || !reveal.current) return;
    reveal.current = false;
    output.current?.scrollIntoView({ block: "nearest" });
  }, [result, error]);
  const media = mediaFor(task, model);
  const { data: details } = useModelCapabilities(
    task === "speech" ? model.model : undefined,
  );
  const hasSecond = !!(second.text.trim() || second.file);
  const choices = labels
    .split(",")
    .map((label) => label.trim())
    .filter(Boolean);
  const mismatch = [first, second].some(
    ({ file }) =>
      file &&
      media !== "media" &&
      media !== (isAudioFile(file.filename) ? "audio" : "image"),
  );
  const speechLength = task === "speech" ? Array.from(first.text).length : 0;
  const tooLong = speechLength > 4096;
  const valid =
    !importing &&
    !tooLong &&
    !mismatch &&
    (task === "vision"
      ? first.file && first.text.trim()
      : task === "audio"
        ? first.file
        : task === "decision"
          ? question.trim() && (first.text.trim() || first.file)
          : first.text.trim() || first.file);
  useEffect(
    () => () => {
      active.current?.abort();
      active.current = null;
    },
    [],
  );
  function edit(patch: Partial<StudioDraft>) {
    setError("");
    change({ ...patch, result: undefined });
  }
  function cancel() {
    active.current?.abort();
    active.current = null;
    setStartedAt(0);
  }
  async function run() {
    if (!model.digest || !valid || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setStartedAt(Date.now());
    reveal.current = true;
    edit({});
    try {
      const value = await runStudio(
        {
          task,
          model: model.model,
          digest: model.digest,
          inputs: hasSecond ? [first, second] : [first],
          question,
          labels: choices,
          language,
          voice,
        },
        controller.signal,
      );
      if (!controller.signal.aborted) change({ result: value });
    } catch (error) {
      if (!controller.signal.aborted)
        setError(
          error instanceof Error
            ? error.message
            : "Couldn’t complete this task.",
        );
    } finally {
      if (active.current === controller) {
        active.current = null;
        setStartedAt(0);
      }
      void client.invalidateQueries({ queryKey: ["runningModels"] });
    }
  }
  function update(value: StudioInput, index = 0) {
    edit(index === 0 ? { first: value } : { second: value });
  }
  return (
    <div className="space-y-4 pb-6">
      {task === "vision" && (
        <>
          <MediaInput
            kind="image"
            {...mediaProps}
            file={first.file}
            onChange={(file) => update({ ...first, file })}
          />
          <div className="flex flex-wrap gap-1.5">
            {imagePrompts.map((prompt, i) => (
              <button
                key={prompt}
                disabled={busy}
                className="model-button"
                aria-pressed={first.text === prompt}
                onClick={() => update({ ...first, text: prompt })}
              >
                {imageLabels[i]}
              </button>
            ))}
          </div>
        </>
      )}
      {task === "audio" && (
        <>
          <MediaInput
            kind="audio"
            {...mediaProps}
            file={first.file}
            onChange={(file) => update({ ...first, file })}
          />
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-medium">Output language</span>
            <ModelSelect
              label="Output language"
              options={languages}
              value={language}
              disabled={busy}
              onChange={(next) => {
                edit({ language: next });
              }}
            />
          </div>
        </>
      )}
      {task === "compare" || task === "decision" ? (
        <>
          {(task === "compare" ? [first, second] : [first]).map(
            (input, index) => (
              <div key={index} className="space-y-2">
                <label className="studio-label">
                  {task === "decision"
                    ? "Input"
                    : index === 0
                      ? "First input"
                      : "Second input (optional)"}
                  <textarea
                    disabled={busy}
                    rows={3}
                    className="studio-field"
                    value={input.text}
                    placeholder={
                      index === 0
                        ? "Enter text…"
                        : "Add another input to compare…"
                    }
                    onChange={(event) =>
                      update({ ...input, text: event.target.value }, index)
                    }
                  />
                </label>
                {(media || input.file) && (
                  <MediaInput
                    compact
                    kind={media ?? "media"}
                    file={input.file}
                    {...mediaProps}
                    onChange={(file) => update({ ...input, file }, index)}
                  />
                )}
              </div>
            ),
          )}
          {task === "decision" && (
            <>
              <label className="studio-label">
                Question
                <input
                  disabled={busy}
                  className="studio-field"
                  value={question}
                  placeholder="Does this describe a bug?"
                  onChange={(event) => {
                    edit({ question: event.target.value });
                  }}
                />
              </label>
              <label className="studio-label">
                Choices (optional)
                <input
                  disabled={busy}
                  className="studio-field"
                  placeholder="Leave empty for yes or no, or separate choices with commas"
                  value={labels}
                  onChange={(event) => {
                    edit({ labels: event.target.value });
                  }}
                />
              </label>
            </>
          )}
        </>
      ) : (
        task !== "audio" && (
          <label className="studio-label">
            {task === "speech"
              ? "Text to read aloud"
              : "Question or instruction"}
            <textarea
              disabled={busy}
              className="studio-field"
              rows={task === "speech" ? 5 : 2}
              value={first.text}
              placeholder={
                task === "speech"
                  ? "Enter the text you want to hear…"
                  : "What’s in this image?"
              }
              onChange={(event) =>
                update({ ...first, text: event.target.value })
              }
            />
          </label>
        )
      )}
      {task === "speech" && (
        <div className="flex justify-between gap-2 items-center">
          <ModelSelect
            label="Voice"
            disabled={busy}
            value={voice}
            onChange={(value) => {
              edit({ voice: value });
            }}
            options={{
              "": "Default voice",
              ...Object.fromEntries(
                (details?.voices ?? []).map((name) => [name, name]),
              ),
            }}
          />
          <span className="text-xs model-muted tabular-nums">
            {speechLength.toLocaleString()} / 4,096
          </span>
        </div>
      )}
      {tooLong && (
        <p role="alert" className="text-sm text-amber-700 dark:text-amber-300">
          Shorten the text to 4,096 characters or fewer to generate speech. Your
          original reply stays unchanged.
        </p>
      )}
      {mismatch && (
        <p role="alert" className="text-sm text-amber-700 dark:text-amber-300">
          This model can’t use one of your files. Remove it or choose a
          compatible model.
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        {busy ? (
          <div className="flex-1 min-w-0">
            <ModelLoading model={model.model} startedAt={startedAt} task />
          </div>
        ) : (
          <span role="status" className="text-xs model-muted">
            {importing
              ? "Preparing file locally…"
              : "On this device · Not saved in chat history"}
          </span>
        )}
        {busy ? (
          <button className="model-button" onClick={cancel}>
            <StopIcon className="size-4" />
            Stop
          </button>
        ) : (
          <button
            className="model-button"
            data-primary=""
            disabled={!valid}
            onClick={() => void run()}
          >
            {task === "compare" && !hasSecond
              ? "Generate embedding"
              : task === "audio" && language
                ? "Translate audio"
                : studioTasks[task].submit}
          </button>
        )}
      </div>
      {(error || result) && (
        <div
          ref={output}
          aria-live="polite"
          className="scroll-mt-24 scroll-mb-5"
        >
          {error && (
            <p
              role="alert"
              className="text-sm text-red-600 dark:text-red-400 [overflow-wrap:anywhere]"
            >
              {error}
            </p>
          )}
          {result && <StudioOutput result={result} />}
        </div>
      )}
    </div>
  );
}
