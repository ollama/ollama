import { StudioLink } from "./StudioLink";
import { useNavigate } from "@tanstack/react-router";
import { studioTasks, toolsFor } from "@/lib/studio";
import { studioIcons } from "@/components/studio/icons";
import { copyTextToClipboard } from "@/utils/clipboard";
import { useState } from "react";
import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import {
  ArrowDownTrayIcon,
  ClipboardDocumentIcon,
  CloudIcon,
  EllipsisHorizontalIcon,
  StopIcon,
  TrashIcon,
} from "@heroicons/react/24/outline";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import type { Model } from "@/gotypes";
import type { RunningModel } from "@/api";
import { useSettings } from "@/hooks/useSettings";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { useUser } from "@/hooks/useUser";
import { Confirmation } from "@/components/ui/confirmation";
import { formatBytes } from "@/lib/formatBytes";
import {
  catalogFeatures,
  featureNames,
  findRunningModel,
  installedRows,
  modelSources,
} from "@/lib/modelCatalog";
import { installedKey, manageModel, publicName } from "@/lib/modelLibrary";
import { refreshInventory } from "@/lib/modelTransfers";
import { ModelNotice, ModelSearch, ModelSelect } from "./Controls";
import { useTransfers } from "@/hooks/useTransfers";
import { useModelChoice } from "./useModelChoice";

type Action = { kind: "remove" | "unload" | "update"; model: Model };

export function InstalledModels({
  models,
  running,
  term,
  onChange,
  discover,
}: {
  models: Model[];
  running?: RunningModel[];
  term: string;
  onChange: (value: string) => void;
  discover: () => void;
}) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const { cloudDisabled } = useCloudStatus();
  const { isAuthenticated } = useUser();
  const { settings, setSettings } = useSettings();
  const { choose, busy, error } = useModelChoice();
  const { queue, find } = useTransfers();
  const [review, setReview] = useState<Action>();
  const [feature, setFeature] = useState("");
  const [source, setSource] = useState("");
  const [notice, setNotice] = useState("");
  const action = useMutation({
    mutationFn: async ({ kind, model }: Action) => {
      if (!model.digest)
        throw new Error("Missing model details. Refresh and try again.");
      if (kind === "update") {
        queue.add(model.model, model.digest);
        return;
      }
      await manageModel(kind, model.model, model.digest);
      if (kind === "remove") {
        const transfer = find(model.model);
        if (transfer) queue.dismiss(transfer.name);
        if (
          installedKey(settings.selectedModel) === installedKey(model.model)
        ) {
          const next = models.find(
            (other) =>
              other !== model && !other.isCloud() && other.chat !== false,
          );
          await setSettings({ SelectedModel: next?.model ?? "" });
        }
      }
    },
    onSuccess: (_, { kind, model }) =>
      setNotice(
        kind === "update"
          ? ""
          : kind === "unload"
            ? model.model + " unloaded."
            : model.model + " removed.",
      ),
    onSettled: (_, __, { kind, model }) => {
      if (kind !== "update") refreshInventory(client, model.model);
    },
  });
  if (!models.length)
    return (
      <ModelNotice
        message="No models installed."
        label="Discover models"
        retry={discover}
      />
    );
  const visible = installedRows(models, running, term, source, feature);
  const failure = error || action.error;
  return (
    <>
      <ModelSearch
        value={term}
        placeholder="Search installed models"
        onChange={onChange}
      />
      <div className="model-filters my-3 flex flex-wrap items-center gap-2">
        <ModelSelect
          label="Installed source"
          options={{ ...modelSources, running: "In memory" }}
          value={source}
          onChange={setSource}
        />
        <ModelSelect
          label="Installed capability"
          options={{ ...catalogFeatures, speech: featureNames.speech }}
          value={feature}
          onChange={setFeature}
        />
        {(feature || source || term.trim()) && (
          <span className="ml-auto text-[13px] model-muted tabular-nums">
            {visible.length} of {models.length}
          </span>
        )}
      </div>
      {failure ? (
        <p className="mt-3 text-red-600 dark:text-red-400" role="alert">
          {failure.message}
        </p>
      ) : notice ? (
        <p role="status" className="model-muted mt-3">
          {notice}
        </p>
      ) : null}
      {!visible.length ? (
        <ModelNotice
          message="No installed models match your search."
          label="Clear search and filters"
          retry={() => {
            setSource("");
            setFeature("");
            onChange("");
          }}
        />
      ) : (
        <div className="model-results model-rows mt-1">
          {visible.map((model) => {
            const name = model.model;
            const remote = model.isCloud();
            const tasks = toolsFor(model);
            const matchingTask = tasks.find(
              (key) => studioTasks[key].feature === feature,
            );
            const loaded = !remote && findRunningModel(running, name);
            const features = (model.capabilities ?? [])
              .map((k) => featureNames[k])
              .filter(Boolean);
            const current =
              installedKey(name) === installedKey(settings.selectedModel);
            const transfer = find(name);
            const locked =
              transfer?.state === "running" ||
              transfer?.state === "queued" ||
              action.isPending;
            const canChoose =
              model.chat !== false &&
              (!remote || (!cloudDisabled && isAuthenticated));
            return (
              <div key={name} className="model-row">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center flex-wrap gap-2">
                    <h2 className="model-name">{name}</h2>
                    {remote ? (
                      <span className="model-tag">
                        <CloudIcon className="size-3.5" />
                        Cloud
                      </span>
                    ) : loaded ? (
                      <span className="model-tag" data-ready="">
                        <span className="size-1.5 rounded-full bg-current" />
                        In memory
                      </span>
                    ) : null}
                    {current && <span className="model-tag">Selected</span>}
                  </div>
                  <p className="model-meta">
                    {[
                      !remote && model.size ? formatBytes(model.size) : "",
                      model.parameterSize,
                      model.format?.toUpperCase(),
                      model.quantization,
                      loaded && loaded.context_length
                        ? Math.round(loaded.context_length / 1024) + "K context"
                        : "",
                      ...features,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                </div>
                {!locked && (!canChoose || matchingTask) && (
                  <StudioLink model={model} preferred={matchingTask} />
                )}
                {canChoose && (
                  <button
                    className="model-button"
                    onClick={() => choose(name)}
                    disabled={busy || locked}
                    aria-label={"Use " + name + " in a new chat"}
                  >
                    Use
                  </button>
                )}
                <Menu>
                  <MenuButton
                    className="icon-button shrink-0"
                    aria-label={"Manage " + name}
                    title="Manage model"
                    disabled={locked}
                  >
                    <EllipsisHorizontalIcon className="size-5 stroke-2" />
                  </MenuButton>
                  <MenuItems
                    transition
                    modal={false}
                    anchor="bottom end"
                    className="action-menu w-56 [--anchor-gap:4px]"
                  >
                    {tasks.map((task) => {
                      const Icon = studioIcons[task];
                      return (
                        <MenuItem key={task}>
                          <button
                            onClick={() =>
                              void navigate({
                                to: "/studio",
                                search: { model: name, task },
                              })
                            }
                          >
                            <Icon />
                            {studioTasks[task].title}
                          </button>
                        </MenuItem>
                      );
                    })}
                    <MenuItem>
                      <button
                        onClick={() =>
                          void copyTextToClipboard(name).then((ok) =>
                            setNotice(
                              ok
                                ? "Model name copied."
                                : "Couldn’t copy the model name.",
                            ),
                          )
                        }
                      >
                        <ClipboardDocumentIcon />
                        Copy model name
                      </button>
                    </MenuItem>
                    {loaded && model.digest && (
                      <MenuItem>
                        <button
                          onClick={() =>
                            action.mutate({ kind: "unload", model })
                          }
                        >
                          <StopIcon />
                          Unload from memory
                        </button>
                      </MenuItem>
                    )}
                    {!remote && model.digest && publicName(name) && (
                      <MenuItem>
                        <button
                          onClick={() => setReview({ kind: "update", model })}
                        >
                          <ArrowDownTrayIcon />
                          Update model…
                        </button>
                      </MenuItem>
                    )}
                    {model.digest && (
                      <MenuItem>
                        <button
                          className="text-red-600 dark:text-red-400"
                          onClick={() => setReview({ kind: "remove", model })}
                        >
                          <TrashIcon />
                          Remove model…
                        </button>
                      </MenuItem>
                    )}
                  </MenuItems>
                </Menu>
              </div>
            );
          })}
        </div>
      )}
      {review && (
        <Confirmation
          title={
            <span className="[overflow-wrap:anywhere]">
              {review.kind === "remove" ? "Remove" : "Update"}{" "}
              {review.model.model}?
            </span>
          }
          accept={review.kind === "remove" ? "Remove" : "Update"}
          destructive={review.kind === "remove"}
          onCancel={() => setReview(undefined)}
          onConfirm={() => {
            setNotice("");
            action.mutate(review);
            setReview(undefined);
          }}
        >
          <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-300">
            {review.kind === "remove"
              ? review.model.isCloud()
                ? "Remove the Cloud shortcut from this device? Your account and chats will be kept."
                : "This removes the model from Ollama on this device, including the terminal and connected apps. Your chats will be kept."
              : "Ollama will check the registry and download any changes. This replaces any custom model saved under the same name."}
          </p>
        </Confirmation>
      )}
    </>
  );
}
