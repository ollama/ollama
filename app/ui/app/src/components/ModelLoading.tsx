import { useEffect, useState } from "react";
import { useRunningModel } from "@/hooks/useRunningModel";
import { CpuChipIcon } from "@heroicons/react/24/outline";

export function ModelLoading({
  model,
  startedAt,
  task = false,
}: {
  model: string;
  startedAt: number;
  task?: boolean;
}) {
  const [now, setNow] = useState(Date.now);
  const readyToCheck = now - startedAt >= 400;
  const { data, isError, isFetchedAfterMount } = useRunningModel(
    model,
    readyToCheck,
    true,
  );
  useEffect(() => {
    let timer: number | undefined;
    const refresh = () => {
      window.clearInterval(timer);
      if (document.hidden) return;
      setNow(Date.now());
      timer = window.setInterval(() => setNow(Date.now()), 500);
    };
    refresh();
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, []);
  if (!readyToCheck)
    return task ? (
      <span className="text-xs model-muted" role="status">
        Starting…
      </span>
    ) : null;
  const loaded = isFetchedAfterMount && data;
  const status = loaded
    ? task
      ? "In memory · Processing"
      : "In memory · Preparing reply"
    : isError
      ? task
        ? "Processing locally"
        : "Preparing local response"
      : "Loading local model";
  return (
    <section className="model-loading my-3 max-w-sm text-[13px] text-neutral-600 dark:text-neutral-300">
      <div className="flex items-center gap-2">
        <CpuChipIcon className="size-4 shrink-0" />
        <span className="font-medium truncate">{model}</span>
        <span className="ml-auto tabular-nums">
          {((now - startedAt) / 1000).toFixed(1)} s
        </span>
      </div>
      <div className="my-2 flex gap-1" aria-hidden="true">
        {[0, 1, 2].map((n) => (
          <span
            key={n}
            className={`h-1 flex-1 rounded-full motion-safe:transition-colors ${n === 0 || (n === 1 && loaded) ? "bg-blue-500" : "bg-neutral-200 dark:bg-neutral-700"}`}
          />
        ))}
      </div>
      <div className="flex justify-between text-xs" role="status">
        <span>{status}</span>
        {loaded && loaded.size > 0 && (
          <span>{(loaded.size / 2 ** 30).toFixed(1)} GiB</span>
        )}
      </div>
    </section>
  );
}
