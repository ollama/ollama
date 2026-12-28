import { useSearch } from "@tanstack/react-router";
import { toolsFor } from "@/lib/studio";
import { StudioLink } from "./StudioLink";
import { DialogPanel, DialogTitle } from "@headlessui/react";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowDownTrayIcon,
  CloudIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import { OverlayDialog } from "@/components/ui/OverlayDialog";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { useUser } from "@/hooks/useUser";
import type { Model } from "@/gotypes";
import {
  downloadSizes,
  matchesDownloadSize,
  installedKey,
  listVariants,
  type LibraryItem,
} from "@/lib/modelLibrary";
import {
  ModelNotice,
  ModelSearch,
  ModelSelect,
  OpenLibraryPage,
} from "./Controls";
import { useModelChoice } from "./useModelChoice";
import { TransferRow } from "./Transfers";
import { useTransfers } from "@/hooks/useTransfers";

export function VariantPicker({
  item,
  models,
  initialTag,
  source,
  size,
  ready,
  onClose,
}: {
  item: LibraryItem;
  models: Model[];
  initialTag: string;
  source: string;
  size: string;
  ready: boolean;
  onClose: () => void;
}) {
  const { cloudDisabled } = useCloudStatus();
  const { isAuthenticated } = useUser();
  const [query, setQuery] = useState(initialTag);
  const { task } = useSearch({ from: "/models" });
  const [limit, setLimit] = useState(size);
  const [type, setType] = useState(source);
  const variants = useQuery({
    queryKey: ["modelLibrary", "variants", item.name],
    queryFn: ({ signal }) => listVariants(item.name, signal),
    retry: false,
    staleTime: 300000,
    refetchOnWindowFocus: false,
  });
  const { queue, find } = useTransfers();
  const { choose, busy, error } = useModelChoice();
  const installed = new Map(
    models.map((model) => [installedKey(model.model), model]),
  );
  const all = variants.data?.filter((v) => !v.cloud || !cloudDisabled) ?? [];
  const matching = all.filter(
    (v) =>
      (type === "" || (type === "cloud") === v.cloud) &&
      matchesDownloadSize(v, limit) &&
      [v.name, v.input, v.context, v.size]
        .join(" ")
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  );
  const chat = !item.features.some(
    (f) =>
      f === "embedding" ||
      f === "decision" ||
      f === "image generation" ||
      f === "speech",
  );
  const mixed = all.some((v) => v.cloud) && all.some((v) => !v.cloud);
  return (
    <OverlayDialog onCancel={onClose}>
      {(close) => (
        <div className="fixed inset-0 flex items-start justify-center px-5 pt-[7.5vh]">
          <DialogPanel className="search-panel variant-panel flex w-full max-w-[640px] flex-col max-h-[85vh] overflow-hidden rounded-2xl bg-white text-neutral-900 shadow-xl dark:bg-neutral-800 dark:text-white">
            <div className="flex shrink-0 items-center justify-between gap-3 px-5 pt-4 pb-2">
              <DialogTitle
                className="min-w-0 flex-1 truncate font-semibold text-lg"
                title={item.name}
              >
                {item.name}
              </DialogTitle>
              <div className="flex items-center">
                <OpenLibraryPage name={item.name} />
                <button
                  className="icon-button"
                  aria-label="Close variants"
                  onClick={close}
                >
                  <XMarkIcon className="size-[18px]" />
                </button>
              </div>
            </div>
            {item.description && (
              <p className="shrink-0 px-5 line-clamp-2 text-sm text-neutral-600 dark:text-neutral-300">
                {item.description}
              </p>
            )}
            <div className="flex flex-wrap shrink-0 items-center gap-2 mx-5 mt-4 mb-2">
              <div className="flex-1 min-w-[9rem]">
                <ModelSearch
                  focus
                  value={query}
                  placeholder={
                    variants.data
                      ? `Filter ${all.length} ${all.length === 1 ? "variant" : "variants"}`
                      : "Filter variants"
                  }
                  onChange={setQuery}
                />
              </div>
              {(mixed || type !== "") && !cloudDisabled && (
                <ModelSelect
                  label="Variant source"
                  options={{ "": "All", local: "Local", cloud: "Cloud" }}
                  value={type}
                  onChange={(v) => {
                    setType(v);
                    if (v === "cloud") setLimit("");
                  }}
                />
              )}
              {type !== "cloud" && all.some((v) => !v.cloud) && (
                <ModelSelect
                  label="Variant size"
                  options={downloadSizes}
                  value={limit}
                  onChange={setLimit}
                />
              )}
            </div>
            {error && (
              <p role="alert" className="px-5 text-sm text-red-500">
                {error.message}
              </p>
            )}
            {!ready && (
              <p className="text-sm model-muted px-5 py-2">
                Waiting for the local inventory before downloading.
              </p>
            )}
            <div
              key={JSON.stringify([query, type, limit])}
              className="model-rows mx-2.5 px-2.5 pb-2 overflow-y-auto overscroll-contain min-h-0 text-sm"
            >
              {variants.isPending ? (
                <ModelNotice message="Loading variants…" />
              ) : variants.isError ? (
                <ModelNotice
                  message={variants.error.message}
                  retry={() => void variants.refetch()}
                />
              ) : !matching.length ? (
                <ModelNotice
                  message={
                    all.length
                      ? "No matching variants."
                      : "No local variants available."
                  }
                  retry={
                    all.length
                      ? () => {
                          setType("");
                          setLimit("");
                          setQuery("");
                        }
                      : undefined
                  }
                  label="Clear filters"
                />
              ) : (
                matching.map((variant) => {
                  const local = installed.get(installedKey(variant.name));
                  const pending = find(variant.name);
                  const remote = variant.cloud || local?.isCloud();
                  const openTask =
                    task && local && toolsFor(local).includes(task);
                  const canUse = local?.chat ?? chat;
                  if (pending && pending.state !== "done")
                    return <TransferRow item={pending} key={variant.name} />;
                  return (
                    <div key={variant.name} className="model-row">
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center flex-wrap gap-1.5">
                          <span className="text-sm font-medium [overflow-wrap:anywhere]">
                            {variant.name}
                          </span>
                          {remote ? (
                            <span className="model-tag">
                              <CloudIcon className="size-3.5" />
                              Cloud
                            </span>
                          ) : local ? (
                            <span className="model-tag" data-ready="">
                              Installed
                            </span>
                          ) : null}
                        </div>
                        <div className="model-meta">
                          {[
                            variant.size,
                            variant.context && variant.context + " context",
                            variant.input,
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      </div>
                      {remote || local ? (
                        !canUse || openTask ? (
                          local && <StudioLink model={local} preferred={task} />
                        ) : remote && !isAuthenticated ? (
                          <span className="model-muted text-xs">
                            Sign in to use
                          </span>
                        ) : (
                          <button
                            className="model-button"
                            aria-label={
                              "Use " + variant.name + " in a new chat"
                            }
                            disabled={busy}
                            onClick={() => choose(local?.model ?? variant.name)}
                          >
                            Use
                          </button>
                        )
                      ) : pending?.state === "done" ? (
                        <span className="model-tag" data-ready="">
                          Installed
                        </span>
                      ) : (
                        <button
                          className="model-button"
                          data-primary=""
                          disabled={!ready}
                          aria-label={
                            "Download " + variant.name + " · " + variant.size
                          }
                          onClick={() => queue.add(variant.name)}
                        >
                          <ArrowDownTrayIcon className="size-4" />
                          <span className="model-extra">Download</span>
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </DialogPanel>
        </div>
      )}
    </OverlayDialog>
  );
}
