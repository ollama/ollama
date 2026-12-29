import { useEffect, useState, useCallback, useRef } from "react";
import { Switch } from "@/components/ui/switch";
import { Input } from "@/components/ui/input";
import { Field, Label, Description } from "@/components/ui/fieldset";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { contextOptions } from "@/lib/contextUsage";
import {
  ClaudeDesktopModelsSettings,
  type ClaudeDesktopModelsSettingsHandle,
} from "@/components/ClaudeDesktopModelsSettings";
import {
  CodexDesktopModelsSettings,
  type CodexDesktopModelsSettingsHandle,
} from "@/components/CodexDesktopModelsSettings";
import {
  WifiIcon,
  FolderIcon,
  BoltIcon,
  WrenchIcon,
  CloudIcon,
  CogIcon,
  ArrowDownTrayIcon,
  ArrowPathIcon,
} from "@heroicons/react/20/solid";
import { Settings as SettingsType } from "@/gotypes";
import { isWindowsPlatform } from "@/lib/platform";
import { settingsMutationScope } from "@/lib/settingsMutationScope";
import { useUser } from "@/hooks/useUser";
import { invalidateDesktopModels } from "@/lib/desktopModels";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useBlocker } from "@tanstack/react-router";
import {
  getSettings,
  type CloudStatusSource,
  type CloudStatusResponse,
  updateCloudSetting,
  updateSettings,
  getInferenceCompute,
} from "@/api";

interface SettingsDefaultsActions {
  updateSettings: (settings: SettingsType) => Promise<unknown>;
  updateCloud: (enabled: boolean) => Promise<unknown>;
  resetChatGPTModels: () => Promise<boolean>;
  resetClaudeMappings: () => Promise<boolean>;
  currentSettings: SettingsType;
  cloudSource: CloudStatusSource;
  onSaved: () => void;
}

interface CloudUpdateRequest {
  enabled: boolean;
  requestId: number;
}

let latestCloudRequestId = 0;
const savedConfirmationDuration = 3000;

export async function applySettingsDefaults({
  updateSettings,
  updateCloud,
  resetChatGPTModels,
  resetClaudeMappings,
  currentSettings,
  cloudSource,
  onSaved,
}: SettingsDefaultsActions): Promise<void> {
  const cloudNeedsReset = cloudSource === "config" || cloudSource === "both";
  const rollbacks: Array<() => Promise<unknown>> = [];

  try {
    if (cloudNeedsReset) {
      await updateCloud(true);
      rollbacks.push(() => updateCloud(false));
    }

    await updateSettings(
      new SettingsType({
        Expose: false,
        Browser: false,
        Models: "",
        Agent: false,
        Tools: false,
        ContextLength: currentSettings.ContextLength,
        AutoUpdateEnabled: true,
      }),
    );
    rollbacks.push(() => updateSettings(currentSettings));

    // Reset app-specific model settings only after the rest of the page has
    // succeeded, because those native profile changes cannot be rolled back
    // with the settings API.
    if (!(await resetChatGPTModels())) {
      throw new Error("ChatGPT models could not be reset");
    }
    if (!(await resetClaudeMappings())) {
      throw new Error("Claude model mappings could not be reset");
    }
  } catch (error) {
    const rollbackErrors: unknown[] = [];
    for (const rollback of rollbacks.reverse()) {
      try {
        await rollback();
      } catch (rollbackError) {
        rollbackErrors.push(rollbackError);
      }
    }
    if (rollbackErrors.length > 0) {
      console.error("Failed to roll back settings reset:", rollbackErrors);
    }
    throw error;
  }

  onSaved();
}

export default function Settings() {
  const queryClient = useQueryClient();
  const [showSaved, setShowSaved] = useState(false);
  const [resettingToDefaults, setResettingToDefaults] = useState(false);
  const [directoryError, setDirectoryError] = useState(false);
  const [resetError, setResetError] = useState<string | null>(null);
  const [hasClaudeDraftChanges, setHasClaudeDraftChanges] = useState(false);
  const [hasCodexDraftChanges, setHasCodexDraftChanges] = useState(false);
  const claudeModelsSettingsRef =
    useRef<ClaudeDesktopModelsSettingsHandle>(null);
  const codexModelsSettingsRef = useRef<CodexDesktopModelsSettingsHandle>(null);
  const savedConfirmationTimeoutRef = useRef<number | null>(null);
  useBlocker({
    shouldBlockFn: () =>
      !window.confirm("Discard unapplied app model changes?"),
    enableBeforeUnload: hasClaudeDraftChanges || hasCodexDraftChanges,
    disabled: !hasClaudeDraftChanges && !hasCodexDraftChanges,
  });
  const { user, isAuthenticated } = useUser();
  const {
    cloudDisabled,
    cloudStatus,
    isKnown: cloudStatusKnown,
  } = useCloudStatus();

  const showSavedConfirmation = useCallback(() => {
    if (savedConfirmationTimeoutRef.current !== null) {
      window.clearTimeout(savedConfirmationTimeoutRef.current);
    }
    setShowSaved(true);
    savedConfirmationTimeoutRef.current = window.setTimeout(() => {
      setShowSaved(false);
      savedConfirmationTimeoutRef.current = null;
    }, savedConfirmationDuration);
  }, []);

  useEffect(
    () => () => {
      if (savedConfirmationTimeoutRef.current !== null) {
        window.clearTimeout(savedConfirmationTimeoutRef.current);
      }
    },
    [],
  );

  const {
    data: settingsData,
    isLoading: loading,
    error,
  } = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
  });

  const { data: inferenceComputeResponse } = useQuery({
    queryKey: ["inferenceCompute"],
    queryFn: getInferenceCompute,
  });

  const defaultContextLength = inferenceComputeResponse?.defaultContextLength;

  const updateSettingsMutation = useMutation({
    scope: settingsMutationScope,
    mutationFn: updateSettings,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["settings"] }),
  });
  // Keep the released position until the saved settings have been read back.
  const settings =
    updateSettingsMutation.isPending && !resettingToDefaults
      ? updateSettingsMutation.variables
      : settingsData?.settings;

  const updateCloudMutation = useMutation({
    scope: settingsMutationScope,
    mutationFn: ({ enabled }: CloudUpdateRequest) =>
      updateCloudSetting(enabled),
    onMutate: async ({ enabled, requestId }: CloudUpdateRequest) => {
      await queryClient.cancelQueries({ queryKey: ["cloudStatus"] });

      const previous = queryClient.getQueryData<CloudStatusResponse | null>([
        "cloudStatus",
      ]);
      if (requestId !== latestCloudRequestId) return { previous };
      const envForcesDisabled =
        previous?.source === "env" || previous?.source === "both";

      queryClient.setQueryData<CloudStatusResponse | null>(
        ["cloudStatus"],
        previous
          ? {
              ...previous,
              disabled: !enabled || envForcesDisabled,
            }
          : {
              disabled: !enabled,
              source: "config",
            },
      );

      return { previous };
    },
    onError: (_error, request, context) => {
      if (request.requestId !== latestCloudRequestId) return;
      if (context?.previous !== undefined) {
        queryClient.setQueryData(["cloudStatus"], context.previous);
      }
    },
    onSuccess: (status, request) => {
      if (request.requestId !== latestCloudRequestId) return;
      queryClient.setQueryData<CloudStatusResponse | null>(
        ["cloudStatus"],
        status,
      );
    },
    onSettled: (_status, _error, request) => {
      if (request.requestId !== latestCloudRequestId) return;
      void invalidateDesktopModels();
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["cloudStatus"] });
    },
  });

  const requestCloudUpdate = (enabled: boolean) => {
    const requestId = ++latestCloudRequestId;
    return updateCloudMutation.mutateAsync({ enabled, requestId });
  };

  const handleChange = useCallback(
    (field: keyof SettingsType, value: boolean | string | number) => {
      if (settings) {
        const updatedSettings = new SettingsType({
          ...settings,
          [field]: value,
        });

        setShowSaved(false);
        updateSettingsMutation.mutate(updatedSettings, {
          onSuccess: showSavedConfirmation,
        });
      }
    },
    [settings, showSavedConfirmation, updateSettingsMutation],
  );

  const handleCloudUpdate = (enabled: boolean) => {
    void requestCloudUpdate(enabled)
      .then(showSavedConfirmation)
      .catch((error) =>
        console.error("Failed to update cloud setting:", error),
      );
  };

  const cloudOverriddenByEnv =
    cloudStatus?.source === "env" || cloudStatus?.source === "both";
  const cloudToggleDisabled = cloudOverriddenByEnv;

  const handleResetToDefaults = async () => {
    const cloudSource = cloudStatus?.source;
    if (!settings || resettingToDefaults || !cloudSource) return;

    setResettingToDefaults(true);
    if (savedConfirmationTimeoutRef.current !== null) {
      window.clearTimeout(savedConfirmationTimeoutRef.current);
      savedConfirmationTimeoutRef.current = null;
    }
    setShowSaved(false);
    setResetError(null);
    try {
      await applySettingsDefaults({
        updateSettings: (defaultSettings) =>
          updateSettingsMutation.mutateAsync(defaultSettings),
        updateCloud: requestCloudUpdate,
        resetChatGPTModels: async () =>
          (await codexModelsSettingsRef.current?.resetToDefaults()) ?? true,
        resetClaudeMappings: async () =>
          (await claudeModelsSettingsRef.current?.resetToDefaults()) ?? true,
        currentSettings: settings,
        cloudSource,
        onSaved: showSavedConfirmation,
      });
    } catch (error) {
      console.error("Failed to reset settings:", error);
      setResetError(
        "Ollama could not reset every setting. Check the settings above and try again.",
      );
    } finally {
      setResettingToDefaults(false);
    }
  };

  if (loading) {
    return null;
  }

  if (error || !settings) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <div className="text-red-500">Failed to load settings</div>
      </div>
    );
  }

  const isWindows = isWindowsPlatform();

  return (
    <div className="flex min-h-0 w-full flex-1 flex-col select-none dark:bg-neutral-900">
      <div className="w-full p-6 overflow-y-auto flex-1 overscroll-contain">
        <fieldset
          disabled={resettingToDefaults}
          aria-busy={resettingToDefaults}
          className="mx-auto min-w-0 max-w-3xl space-y-3 border-0 p-0"
        >
          <h2 className="settings-heading">General</h2>
          <div className="settings-group">
            <div className="divide-y divide-neutral-200 px-5 dark:divide-white/10 [&>*]:py-4">
              <Field>
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-start space-x-3 flex-1">
                    <CloudIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                    <div>
                      <Label>Cloud</Label>
                      <Description>
                        {cloudOverriddenByEnv
                          ? "The OLLAMA_NO_CLOUD environment variable is currently forcing cloud off."
                          : "Enable cloud models and web search."}
                      </Description>
                    </div>
                  </div>
                  <div className="flex-shrink-0">
                    <Switch
                      color="blue"
                      checked={!cloudDisabled}
                      disabled={cloudToggleDisabled}
                      onChange={(checked) => {
                        if (cloudOverriddenByEnv) {
                          return;
                        }
                        handleCloudUpdate(checked);
                      }}
                    />
                  </div>
                </div>
              </Field>

              {window.OLLAMA_PREVIEW ? (
                <div className="flex items-start gap-3">
                  <ArrowDownTrayIcon className="mt-1 size-5 shrink-0" />
                  <div>
                    <p className="text-sm font-medium">Ollama Preview</p>
                    <p className="mt-1 text-[13px] text-neutral-500 dark:text-neutral-400">
                      This local build updates manually. When using an existing
                      server, restart that server to apply its settings.
                    </p>
                  </div>
                </div>
              ) : (
                <Field>
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex items-start space-x-3 flex-1">
                      <ArrowDownTrayIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                      <div>
                        <Label>Auto-download updates</Label>
                        <Description>
                          {settings.AutoUpdateEnabled
                            ? "Automatically download updates when available."
                            : "Updates will not be downloaded automatically."}
                        </Description>
                      </div>
                    </div>
                    <div className="flex-shrink-0">
                      <Switch
                        color="blue"
                        checked={settings.AutoUpdateEnabled}
                        onChange={(checked) =>
                          handleChange("AutoUpdateEnabled", checked)
                        }
                      />
                    </div>
                  </div>
                </Field>
              )}

              {/* Expose Ollama */}
              <Field>
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-start space-x-3 flex-1">
                    <WifiIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                    <div>
                      <Label>Expose Ollama to the network</Label>
                      <Description>
                        Allow other devices or services to access Ollama.
                      </Description>
                    </div>
                  </div>
                  <div className="flex-shrink-0">
                    <Switch
                      color="blue"
                      checked={settings.Expose}
                      onChange={(checked) => handleChange("Expose", checked)}
                    />
                  </div>
                </div>
              </Field>
            </div>
          </div>
          <h2 className="settings-heading">Local models</h2>
          <div className="settings-group">
            <div className="divide-y divide-neutral-200 px-5 dark:divide-white/10 [&>*]:py-4">
              <Field>
                <div className="flex items-start space-x-3">
                  <FolderIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                  <div className="min-w-0 flex-1">
                    <Label>Model location</Label>
                    <Description>Location where models are stored.</Description>
                    <div className="mt-2 flex items-center space-x-2">
                      <Input
                        value={settings.Models || ""}
                        onChange={(e) => handleChange("Models", e.target.value)}
                        readOnly
                      />
                      <Button
                        type="button"
                        color="white"
                        className="px-2"
                        onClick={async () => {
                          setDirectoryError(false);
                          if (window.webview?.selectModelsDirectory) {
                            try {
                              const directory =
                                await window.webview.selectModelsDirectory();
                              if (directory) {
                                handleChange("Models", directory);
                              }
                            } catch (error) {
                              setDirectoryError(true);
                              console.error(
                                "Error selecting models directory:",
                                error,
                              );
                            }
                          }
                        }}
                      >
                        <FolderIcon className="w-4 h-4 mr-1" />
                        Browse
                      </Button>
                    </div>
                    {directoryError && (
                      <p
                        role="alert"
                        className="mt-1 text-sm text-red-600 dark:text-red-300"
                      >
                        Couldn’t open the folder chooser. Try again.
                      </p>
                    )}
                  </div>
                </div>
              </Field>

              {/* Context Length */}
              <Field>
                <div className="flex items-start space-x-3">
                  <CogIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                  <div className="w-full">
                    <Label>Context length</Label>
                    <Description>
                      Default for local models. Click the percentage in chat to
                      adjust a single model. Larger windows use more memory.
                    </Description>
                    <div className="mt-3">
                      <Slider
                        label="Context length"
                        value={
                          settings.ContextLength || defaultContextLength || 0
                        }
                        onChange={(value) => {
                          handleChange("ContextLength", value);
                        }}
                        disabled={
                          !settings.ContextLength && !defaultContextLength
                        }
                        options={contextOptions()}
                      />
                      {updateSettingsMutation.isError &&
                        updateSettingsMutation.variables.ContextLength !==
                          settings.ContextLength && (
                          <p
                            role="alert"
                            className="mt-1 text-sm text-red-600 dark:text-red-300"
                          >
                            Couldn’t save the context length. Try again.
                          </p>
                        )}
                    </div>
                  </div>
                </div>
              </Field>
            </div>
          </div>

          {!isWindows && (
            <section
              aria-labelledby="apps-settings-heading"
              className="space-y-2"
            >
              <h2 id="apps-settings-heading" className="settings-heading">
                Apps
              </h2>
              <ClaudeDesktopModelsSettings
                ref={claudeModelsSettingsRef}
                accountKey={`${user?.id ?? "signed-out"}:${user?.plan ?? ""}:${cloudStatusKnown ? cloudDisabled : "unknown"}`}
                includeCloudModels={
                  isAuthenticated && cloudStatusKnown && !cloudDisabled
                }
                onDraftChange={setHasClaudeDraftChanges}
                showSectionHeading={false}
              />
              <CodexDesktopModelsSettings
                ref={codexModelsSettingsRef}
                accountKey={`${user?.id ?? "signed-out"}:${user?.plan ?? ""}:${cloudDisabled ? "cloud-off" : "cloud-on"}`}
                onDraftChange={setHasCodexDraftChanges}
              />
            </section>
          )}

          {/* Agent Mode */}
          {window.OLLAMA_TOOLS && (
            <div className="overflow-hidden rounded-xl bg-white dark:bg-neutral-800">
              <div className="space-y-4 p-4">
                <Field>
                  <div className="flex items-center justify-between">
                    <div className="flex items-start space-x-3">
                      <BoltIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                      <div>
                        <Label>Enable Agent Mode</Label>
                        <Description>
                          Use multi-turn tools to fulfill user requests
                        </Description>
                      </div>
                    </div>
                    <Switch
                      color="blue"
                      checked={settings.Agent}
                      onChange={(checked) => handleChange("Agent", checked)}
                    />
                  </div>
                </Field>

                {/* Tools Mode */}
                <Field>
                  <div className="flex items-center justify-between">
                    <div className="flex items-start space-x-3">
                      <WrenchIcon className="mt-1 h-5 w-5 flex-shrink-0 text-black dark:text-neutral-100" />
                      <div>
                        <Label>Enable Tools Mode</Label>
                        <Description>
                          Use single-turn tools to fulfill user requests
                        </Description>
                      </div>
                    </div>
                    <Switch
                      color="blue"
                      checked={settings.Tools}
                      onChange={(checked) => handleChange("Tools", checked)}
                    />
                  </div>
                </Field>
              </div>
            </div>
          )}

          {/* Reset button */}
          <div className="flex items-center justify-between gap-4 px-4">
            {resetError ? (
              <p
                role="alert"
                className="text-xs text-red-600 dark:text-red-400"
              >
                {resetError}
              </p>
            ) : (
              <span />
            )}
            <Button
              type="button"
              color="white"
              className="px-3"
              disabled={resettingToDefaults || !cloudStatusKnown}
              onClick={() => void handleResetToDefaults()}
            >
              {resettingToDefaults && (
                <ArrowPathIcon data-slot="icon" className="animate-spin" />
              )}
              {resettingToDefaults ? "Resetting…" : "Reset to defaults"}
            </Button>
          </div>
        </fieldset>

        {/* Saved indicator */}
        {showSaved && (
          <div className="settings-saved fixed bottom-4 left-1/2 -translate-x-1/2 z-50">
            <Badge
              color="green"
              className="!bg-green-500 !text-white dark:!bg-green-600"
            >
              Saved
            </Badge>
          </div>
        )}
      </div>
    </div>
  );
}
