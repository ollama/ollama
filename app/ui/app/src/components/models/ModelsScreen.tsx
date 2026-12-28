import { useState } from "react";
import { ArrowPathIcon } from "@heroicons/react/24/outline";
import { useQueryClient } from "@tanstack/react-query";
import { useInstalledModels } from "@/hooks/useModels";
import { useRunningModels } from "@/hooks/useRunningModel";
import { studioTasks, type StudioTask } from "@/lib/studio";
import { initialFilters } from "@/lib/modelLibrary";
import { ModelNotice, OpenLibraryPage } from "./Controls";
import { Transfers } from "./Transfers";
import { DiscoverModels } from "./DiscoverModels";
import { InstalledModels } from "./InstalledModels";

export function ModelsScreen({ task }: { task?: StudioTask }) {
  const [installed, setInstalled] = useState(() => navigator.onLine === false);
  const [filters, setFilters] = useState(() => {
    if (!task) return initialFilters;
    const { feature, query } = studioTasks[task];
    return {
      ...initialFilters,
      source: "local",
      q: query,
      feature: query ? "" : feature,
    };
  });
  const [localTerm, setLocalTerm] = useState("");
  const inventory = useInstalledModels();
  const running = useRunningModels(installed);
  const client = useQueryClient();
  const models = inventory.data ?? [];
  const refresh = () => {
    void inventory.refetch();
    if (installed) void running.refetch();
    else void client.invalidateQueries({ queryKey: ["modelLibrary"] });
  };
  return (
    <div className="model-library">
      <div className="library-body">
        <header className="mb-4 flex items-center justify-between gap-1">
          <div
            role="group"
            aria-label="Model library"
            className="model-tabs"
            data-installed={installed}
          >
            <button
              aria-pressed={!installed}
              onClick={() => setInstalled(false)}
            >
              Discover
            </button>
            <button aria-pressed={installed} onClick={() => setInstalled(true)}>
              Installed
              {inventory.data && (
                <span className="ml-1.5 opacity-65 tabular-nums">
                  {models.length}
                </span>
              )}
            </button>
          </div>
          <div className="flex items-center">
            {!installed && <OpenLibraryPage />}
            <button
              className="icon-button model-muted"
              aria-label="Refresh models"
              title="Refresh models"
              onClick={refresh}
              disabled={inventory.isFetching}
            >
              <ArrowPathIcon
                className={`size-4 stroke-2 ${inventory.isFetching ? "opacity-50" : ""}`}
              />
            </button>
          </div>
        </header>
        <Transfers />
        {inventory.isError && (
          <ModelNotice
            message="Couldn’t read installed models. Check that Ollama is running."
            retry={refresh}
          />
        )}
        {installed ? (
          !inventory.isError &&
          (inventory.isLoading ? (
            <ModelNotice message="Reading installed models…" />
          ) : (
            <InstalledModels
              models={models}
              running={running.data}
              term={localTerm}
              onChange={setLocalTerm}
              discover={() => setInstalled(false)}
            />
          ))
        ) : (
          <DiscoverModels
            models={models}
            ready={!!inventory.data && !inventory.isError}
            filters={filters}
            setFilters={setFilters}
          />
        )}
      </div>
    </div>
  );
}
