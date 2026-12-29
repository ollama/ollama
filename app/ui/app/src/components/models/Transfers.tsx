import {
  PauseIcon,
  XMarkIcon,
  ArrowPathIcon,
  CheckIcon,
} from "@heroicons/react/24/outline";
import { useTransfers } from "@/hooks/useTransfers";
import { useQueryClient } from "@tanstack/react-query";
import {
  downloadStatus,
  layerPercentage,
  isMetadataLayer,
} from "@/lib/modelLibrary";
import { transfersFor, type Transfer } from "@/lib/modelTransfers";
import { formatBytes } from "@/lib/formatBytes";

export function TransferRow({ item }: { item: Transfer }) {
  const queue = transfersFor(useQueryClient());
  const { name, state, progress, digest, error } = item;
  const hasBytes =
    (state === "running" || state === "paused") &&
    !!progress?.total &&
    !isMetadataLayer(progress);
  const percent = hasBytes ? layerPercentage(progress) : undefined;
  const status =
    state === "running"
      ? downloadStatus(progress)
      : state === "done"
        ? digest
          ? "Updated"
          : "Installed"
        : state === "failed"
          ? error
          : state === "queued"
            ? "Queued"
            : "Paused";
  return (
    <div className="model-transfer flex items-center gap-2 text-sm py-2.5">
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-1.5 font-medium">
          {state === "done" && (
            <CheckIcon className="size-4 shrink-0 stroke-2 text-emerald-600 dark:text-emerald-400" />
          )}
          <span className="truncate" title={name}>
            {name}
          </span>
        </div>
        <div
          className={`mt-0.5 text-xs break-words tabular-nums ${state === "failed" ? "text-red-600 dark:text-red-400" : "model-muted"}`}
        >
          {status}
          {hasBytes && progress?.total
            ? ` · ${formatBytes(progress.completed ?? 0)} / ${formatBytes(progress.total)} · ${percent}%`
            : null}
        </div>
        {percent !== undefined && (
          <div
            role="progressbar"
            aria-label={"Layer download for " + name}
            aria-valuenow={percent}
            className="mt-2 h-1 rounded-full overflow-hidden bg-neutral-200 dark:bg-neutral-700"
          >
            <div
              className="h-full origin-left rounded-full bg-blue-500 motion-safe:transition-transform motion-safe:duration-150"
              style={{ transform: `scaleX(${percent / 100})` }}
            />
          </div>
        )}
      </div>
      {state === "running" && (
        <button
          className="icon-button"
          aria-label={"Pause " + name}
          title="Pause"
          onClick={() => queue.pause(name)}
        >
          <PauseIcon className="size-4 stroke-2" />
        </button>
      )}
      {(state === "paused" || state === "failed") && (
        <button
          className="model-button"
          onClick={() => queue.add(name, digest)}
        >
          <ArrowPathIcon className="size-3.5" />
          {state === "paused" ? "Resume" : "Retry"}
        </button>
      )}
      <button
        className="icon-button"
        title={
          state === "queued" || state === "running"
            ? "Cancel download"
            : "Dismiss"
        }
        aria-label={
          (state === "queued" || state === "running"
            ? "Cancel download of "
            : "Dismiss ") + name
        }
        onClick={() => queue.dismiss(name)}
      >
        <XMarkIcon className="size-4 stroke-2" />
      </button>
    </div>
  );
}

export function Transfers() {
  const { entries } = useTransfers();
  if (!entries.length) return null;
  return (
    <section
      aria-label="Downloads"
      className="mb-4 mt-2 max-h-[28vh] overflow-y-auto rounded-xl bg-neutral-500/[.075] px-3.5 model-rows"
    >
      {entries.map((item) => (
        <TransferRow key={item.name} item={item} />
      ))}
    </section>
  );
}
