import { useEffect, useMemo, useState } from "react";
import { useInfiniteQuery } from "@tanstack/react-query";
import {
  ArrowDownTrayIcon,
  ChevronRightIcon,
  CloudIcon,
} from "@heroicons/react/24/outline";
import type { Model } from "@/gotypes";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import {
  initialFilters,
  downloadSizes,
  installedKey,
  searchLibrary,
  type LibraryFilters,
  type LibraryItem,
} from "@/lib/modelLibrary";
import { ModelNotice, ModelSearch, ModelSelect } from "./Controls";
import {
  catalogFeatures,
  featureNames,
  modelSources,
} from "@/lib/modelCatalog";
import { VariantPicker } from "./VariantPicker";

const sorts = {
  "": "Featured",
  popular: "Popular",
  newest: "Newest",
  name: "Name",
  context: "Context",
  price: "Price",
};

export function DiscoverModels({
  models,
  ready,
  filters,
  setFilters,
}: {
  models: Model[];
  ready: boolean;
  filters: LibraryFilters;
  setFilters: (next: LibraryFilters) => void;
}) {
  const { cloudDisabled } = useCloudStatus();
  const [item, setItem] = useState<LibraryItem>();
  const [q, setQ] = useState(filters.q);
  const [family, tag] = q.trim().split(":", 2);
  const query = {
    ...filters,
    q: family,
    size: filters.source === "cloud" && !cloudDisabled ? "" : filters.size,
    source: cloudDisabled ? "local" : filters.source,
  };
  const editing = q !== filters.q;
  useEffect(() => {
    if (!editing) return;
    const timer = window.setTimeout(() => setQ(filters.q), 320);
    return () => window.clearTimeout(timer);
  }, [filters.q, editing]);
  const results = useInfiniteQuery({
    queryKey: ["modelLibrary", "search", query],
    queryFn: ({ signal, pageParam }) => searchLibrary(query, pageParam, signal),
    initialPageParam: 1,
    getNextPageParam: (last, pages) =>
      last.more ? pages.length + 1 : undefined,
    enabled: !editing,
    networkMode: "always",
    retry: false,
    staleTime: 300000,
    refetchOnWindowFocus: false,
  });
  const entries = useMemo(() => {
    const unique = new Map<string, LibraryItem>();
    for (const page of results.data?.pages ?? [])
      for (const model of page.models) unique.set(model.name, model);
    return [...unique.values()];
  }, [results.data]);
  const installed = new Set(
    models.map((model) => installedKey(model.model).split(":")[0]),
  );
  function update(key: keyof LibraryFilters) {
    return (value: string) => setFilters({ ...filters, [key]: value });
  }
  return (
    <>
      <ModelSearch
        value={filters.q}
        placeholder="Search Ollama models"
        onChange={update("q")}
      />
      <div className="model-filters my-3 flex flex-wrap items-center gap-2">
        {!cloudDisabled && (
          <ModelSelect
            label="Model source"
            value={filters.source}
            options={modelSources}
            onChange={update("source")}
          />
        )}
        <ModelSelect
          label="Model capability"
          value={filters.feature}
          options={catalogFeatures}
          onChange={update("feature")}
        />
        {query.source !== "cloud" && (
          <ModelSelect
            label="Download size"
            value={filters.size}
            options={downloadSizes}
            onChange={update("size")}
          />
        )}
        <div className="ml-auto">
          <ModelSelect
            label="Sort models"
            value={filters.sort}
            options={sorts}
            onChange={update("sort")}
          />
        </div>
      </div>
      {editing || results.isPending ? (
        <ModelNotice message="Searching Ollama…" />
      ) : results.isError && !results.data ? (
        <ModelNotice
          message={results.error.message}
          retry={() => void results.refetch()}
        />
      ) : entries.length === 0 ? (
        <ModelNotice
          message="No models match your search."
          label="Clear search and filters"
          retry={() => setFilters(initialFilters)}
        />
      ) : (
        <div className="model-results model-rows">
          {entries.map((model) => {
            const hasCloud = !cloudDisabled && model.features.includes("cloud");
            const capabilities = model.features
              .filter((f) => f !== "cloud")
              .map((f) => featureNames[f] ?? f);
            const selected = installed.has(installedKey(model.name));
            return (
              <button
                key={model.name}
                onClick={() => setItem(model)}
                className="model-row"
                aria-label={"View variants for " + model.name}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <h2 className="model-name">{model.name}</h2>
                    {selected && (
                      <span className="model-tag" data-ready="">
                        Installed
                      </span>
                    )}
                    {hasCloud && (
                      <span className="model-tag">
                        <CloudIcon className="size-3.5" />
                        Cloud
                      </span>
                    )}
                    {model.downloads && (
                      <span className="ml-auto inline-flex items-center gap-1 text-xs tabular-nums model-muted">
                        <ArrowDownTrayIcon className="size-3.5" />
                        {model.downloads}
                      </span>
                    )}
                  </div>
                  {model.description && (
                    <p className="mt-1.5 line-clamp-2 text-sm leading-[1.4rem] text-neutral-700 dark:text-neutral-300">
                      {model.description}
                    </p>
                  )}
                  <div className="model-details model-meta">
                    {model.context && <span>{model.context} context</span>}
                    {capabilities.length > 0 && (
                      <span>{capabilities.join(", ")}</span>
                    )}
                    {model.sizes.length > 0 && (
                      <span className="truncate">
                        {model.sizes.slice(0, 5).join("  ·  ")}
                        {model.sizes.length > 5 ? "…" : ""}
                      </span>
                    )}
                  </div>
                </div>
                <ChevronRightIcon className="size-4 shrink-0 model-muted" />
              </button>
            );
          })}
        </div>
      )}
      {!editing && results.hasNextPage && (
        <div className="py-4 text-center">
          {results.isFetchNextPageError && (
            <div role="alert" className="mb-2 model-muted">
              {results.error.message}
            </div>
          )}
          <button
            className="model-button"
            disabled={results.isFetchingNextPage}
            onClick={() => void results.fetchNextPage()}
          >
            {results.isFetchingNextPage
              ? "Loading…"
              : results.isFetchNextPageError
                ? "Try again"
                : "Show more models"}
          </button>
        </div>
      )}
      {item && (
        <VariantPicker
          item={item}
          models={models}
          initialTag={tag ?? ""}
          ready={ready}
          source={query.source}
          size={query.size}
          onClose={() => setItem(undefined)}
        />
      )}
    </>
  );
}
