import { Link } from "@/components/ui/link";
import { Transition } from "@headlessui/react";
import { useComposerMenu } from "@/hooks/useComposerMenu";
import {
  useState,
  useRef,
  useMemo,
  useEffect,
  forwardRef,
  type JSX,
} from "react";
import { Model } from "@/gotypes";
import { useSelectedModel } from "@/hooks/useSelectedModel";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getCloudCatalog, getModelUpstreamInfo, isCloudName } from "@/api";
import { useModelCapabilities } from "@/hooks/useModelCapabilities";
import { useRunningModels } from "@/hooks/useRunningModel";
import { useFeaturedModels } from "@/hooks/useFeaturedModels";
import { useUser } from "@/hooks/useUser";
import {
  catalogKey,
  catalogRows,
  features,
  type ModelSource,
} from "@/lib/modelCatalog";
import {
  ArrowDownTrayIcon,
  CircleStackIcon,
  ChevronRightIcon,
  CheckIcon,
  MagnifyingGlassIcon,
  ChevronDownIcon,
  CloudIcon,
  ComputerDesktopIcon,
} from "@heroicons/react/24/outline";

const stalenessCheckCache = new Map<string, number>();

export const ModelPicker = forwardRef<
  HTMLButtonElement,
  {
    chatId?: string;
    contextLength?: number;
    onModelSelect?: () => void;
    onEscape?: () => void;
    isDisabled?: boolean;
  }
>(function ModelPicker(
  { chatId, onModelSelect, onEscape, isDisabled, contextLength },
  ref,
): JSX.Element {
  const { dropdownRef, isOpen, setIsOpen, menuProps } =
    useComposerMenu(onEscape);
  const { selectedModel, setSettings, models, loading } =
    useSelectedModel(chatId);
  const queryClient = useQueryClient();
  const checkModelStaleness = async (model: Model) => {
    if (
      !model ||
      !model.model ||
      model.isCloud() ||
      model.digest === undefined ||
      model.digest === ""
    )
      return;

    // Check cache - only check staleness every 5 minutes per model
    const now = Date.now();
    const lastChecked = stalenessCheckCache.get(model.model);
    if (lastChecked && now - lastChecked < 5 * 60 * 1000) return;
    stalenessCheckCache.set(model.model, now);

    try {
      const upstreamInfo = await getModelUpstreamInfo(model);

      if (upstreamInfo.stale) {
        const currentStaleModels =
          queryClient.getQueryData<Map<string, boolean>>(["staleModels"]) ||
          new Map();
        const newMap = new Map(currentStaleModels);
        newMap.set(model.model, true);
        queryClient.setQueryData(["staleModels"], newMap);
      }
    } catch (error) {
      console.error("Failed to check model staleness:", error);
    }
  };

  useEffect(() => {
    if (selectedModel && !loading) {
      checkModelStaleness(selectedModel);
    }
  }, [selectedModel?.model, loading]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (isOpen)
      void queryClient.refetchQueries(
        { queryKey: ["models", ""], stale: true },
        { cancelRefetch: false },
      );
  }, [isOpen, queryClient]);

  const handleModelSelect = (model: Model) => {
    setSettings({ SelectedModel: model.model });
    setIsOpen(false);
    onModelSelect?.();
  };

  return (
    <div className="relative min-w-0 max-w-[min(44vw,17rem)]" ref={dropdownRef}>
      <button
        ref={ref}
        type="button"
        title={
          selectedModel
            ? `${selectedModel.model} · ${selectedModel.isCloud() ? "Cloud" : selectedModel.digest ? "Local" : "Download on send"}`
            : "Select model"
        }
        aria-label="Select model"
        aria-expanded={isOpen}
        disabled={isDisabled}
        onClick={() => setIsOpen(!isOpen)}
        onMouseDown={(e) => e.stopPropagation()}
        onDoubleClick={(e) => e.stopPropagation()}
        className="flex h-9 max-w-full items-center gap-2 rounded-lg px-2.5 text-sm font-medium hover:bg-neutral-100 dark:hover:bg-white/10"
      >
        {selectedModel &&
          (selectedModel.isCloud() ? (
            <CloudIcon className="size-4 shrink-0" />
          ) : selectedModel.digest ? (
            <ComputerDesktopIcon className="size-4 shrink-0" />
          ) : (
            <ArrowDownTrayIcon className="size-4 shrink-0" />
          ))}
        <span className="truncate">
          {selectedModel?.model || (isDisabled ? "Loading…" : "Select a model")}
        </span>
        <ChevronDownIcon className="size-3 shrink-0" />
      </button>
      <Transition
        {...menuProps}
        aria-label="Model catalog"
        className="composer-menu flex flex-col absolute z-50 w-[23rem] rounded-2xl overflow-hidden bg-white border border-neutral-200 text-neutral-800 shadow-xl dark:border-white/10 dark:bg-neutral-800 dark:text-white"
      >
        <Catalog
          models={models}
          selected={selectedModel}
          contextLength={contextLength}
          choose={handleModelSelect}
        />
      </Transition>
    </div>
  );
});

function Catalog({
  models,
  selected,
  contextLength,
  choose,
}: {
  models: Model[];
  selected: Model | null;
  contextLength?: number;
  choose: (model: Model) => void;
}) {
  const { cloudDisabled } = useCloudStatus();
  const { user, isAuthenticated } = useUser();
  const { data: featured = [] } = useFeaturedModels();
  const { data: running } = useRunningModels();
  const { data: selectedDetails } = useModelCapabilities(selected?.model);
  const [query, setQuery] = useState("");
  const [source, setSource] = useState<ModelSource>("All");
  const [feature, setFeature] = useState("");
  const [highlight, setHighlight] = useState<string>();
  const list = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const cloudEnabled = isAuthenticated && !cloudDisabled;
  const cloud = useQuery({
    queryKey: ["cloud-catalog", user?.name],
    queryFn: getCloudCatalog,
    enabled: cloudEnabled,
    staleTime: 300000,
    retry: false,
    refetchOnWindowFocus: false,
  });
  const rows = useMemo(
    () =>
      catalogRows(
        models,
        cloudEnabled ? (cloud.data ?? []) : [],
        featured,
        query,
        source,
        feature,
        running,
        selected && selectedDetails
          ? { name: selected.model, details: selectedDetails, contextLength }
          : undefined,
      ),
    [
      models,
      cloudEnabled,
      cloud.data,
      featured,
      query,
      source,
      feature,
      running,
      selected,
      selectedDetails,
      contextLength,
    ],
  );
  const term = query.trim().toLowerCase();
  const [lookup, setLookup] = useState("");
  const explicitCloud = isCloudName(term);
  const canLookUp =
    (explicitCloud
      ? cloudEnabled && source !== "Installed"
      : source === "All" && !feature) &&
    /^[a-z0-9][a-z0-9:_./-]*$/.test(term) &&
    !term.includes("..") &&
    !rows.some((r) => catalogKey(r.model.model) === catalogKey(term));
  useEffect(() => {
    if (!canLookUp) return;
    const timer = window.setTimeout(() => setLookup(term), 450);
    return () => window.clearTimeout(timer);
  }, [term, canLookUp]);
  const library = useQuery({
    queryKey: ["model-upstream", lookup],
    queryFn: () => getModelUpstreamInfo(new Model({ model: lookup })),
    enabled: canLookUp && !explicitCloud && term === lookup,
    staleTime: 300000,
    refetchOnWindowFocus: false,
    retry: false,
  });
  // A full cloud tag may work even when the account catalog is incomplete.
  const cloudTag =
    canLookUp && explicitCloud && term === lookup ? term : undefined;
  const details = useModelCapabilities(cloudTag);
  const extra =
    cloudTag && details.data?.capabilities?.includes("completion")
      ? catalogRows(
          [],
          [
            Object.assign(new Model({ model: cloudTag }), {
              capabilities: details.data.capabilities,
            }),
          ],
          featured,
          term,
          source,
          feature,
          undefined,
          { name: cloudTag, details: details.data },
        )
      : [];
  const available =
    canLookUp && !explicitCloud && term === lookup && library.data?.exists
      ? [
          ...rows,
          {
            model: new Model({ model: term }),
            hint: "Download on send",
            remote: false,
            installed: false,
            description: undefined,
          },
        ]
      : [...rows, ...extra];
  const selectedIndex =
    selected && !term && source === "All" && !feature
      ? available.findIndex(
          (r) => catalogKey(r.model.model) === catalogKey(selected.model),
        )
      : -1;
  const choices =
    selectedIndex > 0
      ? [
          available[selectedIndex],
          ...available.slice(0, selectedIndex),
          ...available.slice(selectedIndex + 1),
        ]
      : available;
  const active = Math.max(
    0,
    choices.findIndex(
      (r) => catalogKey(r.model.model) === catalogKey(highlight ?? ""),
    ),
  );
  const sources: ModelSource[] = cloudDisabled
    ? ["All", "Installed"]
    : ["All", "Installed", "Cloud"];
  useEffect(() => {
    if (!active && list.current) list.current.scrollTop = 0;
    else list.current?.children[active]?.scrollIntoView({ block: "nearest" });
  }, [active, feature, source, term]);
  function reset() {
    setHighlight(undefined);
    if (list.current) list.current.scrollTop = 0;
  }
  return (
    <>
      <div className="flex items-center px-3 py-2.5 gap-2">
        <MagnifyingGlassIcon className="size-4 shrink-0 text-neutral-500 dark:text-neutral-400" />
        <input
          ref={input}
          data-menu-search=""
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            reset();
          }}
          aria-label="Find a model"
          placeholder="Find a model"
          autoCorrect="off"
          autoCapitalize="off"
          spellCheck={false}
          className="min-w-0 flex-1 text-sm bg-transparent outline-none"
          role="combobox"
          aria-expanded="true"
          aria-controls="model-results"
          aria-activedescendant={
            choices[active] ? "model-" + active : undefined
          }
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing || choices.length === 0) return;
            if (e.key === "Enter") {
              e.preventDefault();
              choose(choices[active].model);
            } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              const next =
                (active + (e.key === "ArrowUp" ? -1 : 1) + choices.length) %
                choices.length;
              setHighlight(choices[next].model.model);
            }
          }}
        />
      </div>
      <div className="flex gap-0.5 px-2 pb-2 border-b border-neutral-200 dark:border-white/10 text-xs font-medium">
        {sources.map((value) => (
          <button
            type="button"
            key={value}
            aria-pressed={source === value}
            className="px-2.5 py-1.5 rounded-lg text-neutral-600 dark:text-neutral-300 hover:bg-neutral-500/10 aria-pressed:bg-neutral-500/15 aria-pressed:text-neutral-950 dark:aria-pressed:text-white"
            onClick={() => {
              setSource(value);
              reset();
              input.current?.focus({ preventScroll: true });
            }}
          >
            {value}
          </button>
        ))}
        <label className="relative flex items-center ml-auto rounded-lg hover:bg-neutral-500/10">
          <select
            aria-label="Filter by capability"
            value={feature}
            onChange={(e) => {
              setFeature(e.target.value);
              reset();
            }}
            className="appearance-none py-1.5 pl-2 pr-6 cursor-pointer bg-transparent"
          >
            <option value="">All features</option>
            {Object.entries(features).map(([v, name]) => (
              <option key={v} value={v}>
                {name}
              </option>
            ))}
          </select>
          <ChevronDownIcon className="absolute pointer-events-none right-1.5 size-3" />
        </label>
      </div>
      <div
        className="p-1.5 min-h-0 overflow-y-auto overscroll-contain text-sm"
        role="listbox"
        aria-label="Models"
        id="model-results"
        ref={list}
      >
        {choices.map(({ model, installed, remote, hint, description }, i) => {
          const Icon = remote
            ? CloudIcon
            : installed
              ? ComputerDesktopIcon
              : ArrowDownTrayIcon;
          const chosen =
            catalogKey(model.model) === catalogKey(selected?.model ?? "");
          return (
            <button
              key={model.model}
              type="button"
              role="option"
              aria-selected={chosen}
              id={"model-" + i}
              title={[model.model, hint, description]
                .filter(Boolean)
                .join("\n")}
              className={
                "flex items-center w-full text-left gap-2.5 rounded-lg px-2.5 py-2 focus-visible:bg-neutral-500/10 " +
                (i === active ? "bg-neutral-500/10" : "")
              }
              onPointerMove={() => {
                if (i !== active) setHighlight(model.model);
              }}
              onClick={() => choose(model)}
            >
              <Icon className="size-[17px] shrink-0 text-neutral-600 dark:text-neutral-300" />
              <span className="flex-1 min-w-0">
                <span className="block truncate font-medium">
                  {model.model}
                </span>
                <span className="block text-xs leading-4 text-neutral-500 dark:text-neutral-400">
                  {hint}
                </span>
              </span>
              {chosen && <CheckIcon className="size-4 shrink-0 stroke-2" />}
            </button>
          );
        })}
        {!choices.length && (
          <div
            role="status"
            className="px-2 py-4 text-center text-neutral-500 dark:text-neutral-400"
          >
            {cloud.isLoading ||
            library.isFetching ||
            details.isLoading ||
            (canLookUp && term !== lookup)
              ? "Searching…"
              : cloud.isError && source === "Cloud"
                ? "Couldn’t load your cloud models."
                : feature
                  ? "No models report this feature."
                  : "No models found"}
          </div>
        )}
      </div>
      <Link
        to="/models"
        draggable={false}
        className="flex items-center shrink-0 gap-2.5 px-4 py-2.5 text-sm font-medium border-t border-neutral-200 dark:border-white/10 hover:bg-neutral-500/10"
      >
        <CircleStackIcon className="size-4" />
        Browse models
        <ChevronRightIcon className="ml-auto size-3.5" />
      </Link>
    </>
  );
}
