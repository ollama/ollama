import { useEffect, useMemo, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { useModels } from "./useModels";
import { useChat } from "./useChats";
import { useSettings } from "./useSettings.ts";
import { Model } from "@/gotypes";
import { getTotalVRAM } from "@/utils/vram.ts";
import { getInferenceCompute } from "@/api";
import { useCloudStatus } from "./useCloudStatus";

export function recommendDefaultModel(totalVRAM: number): string {
  const vram = Math.max(0, Number(totalVRAM) || 0);

  if (vram < 6) {
    return "gemma3:1b";
  } else if (vram < 16) {
    return "gemma3:4b";
  }
  return "gpt-oss:20b";
}

function normalizeModelName(name: string): string {
  const trimmed = name.trim();
  if (!trimmed) return "";
  return trimmed.includes(":") ? trimmed : `${trimmed}:latest`;
}

function matchesModelName(a?: string, b?: string): boolean {
  if (!a || !b) return false;
  return a === b || normalizeModelName(a) === normalizeModelName(b);
}

function isHarmonyPlatform(): boolean {
  return typeof window !== "undefined" && window.OLLAMA_PLATFORM === "harmonyos";
}

export function useSelectedModel(currentChatId?: string, searchQuery?: string) {
  const isHarmony = isHarmonyPlatform();
  const { settings, settingsData, setSettings } = useSettings();
  const { data: allAvailableModels = [], isLoading: isAllModelsLoading, isError: modelsError } =
    useModels("");
  const { data: models = [], isLoading } = useModels(searchQuery || "");
  const { cloudDisabled } = useCloudStatus();
  const { data: chatData, isLoading: isChatLoading } = useChat(
    currentChatId && currentChatId !== "new" ? currentChatId : "",
  );

  const { data: inferenceComputeResponse } = useQuery({
    queryKey: ["inferenceCompute"],
    queryFn: getInferenceCompute,
    enabled: !isHarmony && !settings.selectedModel,
  });

  const inferenceComputes = inferenceComputeResponse?.inferenceComputes || [];

  const totalVRAM = useMemo(
    () => getTotalVRAM(inferenceComputes),
    [inferenceComputes],
  );

  const recommendedModel = useMemo(
    () => recommendDefaultModel(totalVRAM),
    [totalVRAM],
  );

  // Track which chat we've already restored the model for
  const restoredChatRef = useRef<string | null>(null);

  const selectedModel: Model | null = useMemo(() => {
    // If cloud is disabled and selected model ends with cloud, switch to a local default.
    if (cloudDisabled && settings.selectedModel?.endsWith("cloud")) {
      return (
        models.find((m) => m.model === recommendedModel) ||
        models.find((m) => !m.isCloud()) ||
        models.find((m) => m.digest === undefined || m.digest === "") ||
        models[0] ||
        null
      );
    }

    // Migration logic: if turboEnabled is true and selectedModel is a base model,
    // migrate to the cloud version and disable turboEnabled permanently
    // TODO: remove this logic in a future release
    const baseModelsToMigrate = [
      "gpt-oss:20b",
      "gpt-oss:120b",
      "deepseek-v3.1:671b",
      "qwen3-coder:480b",
    ];
    const shouldMigrate =
      !cloudDisabled &&
      settings.turboEnabled &&
      baseModelsToMigrate.includes(settings.selectedModel);

    if (shouldMigrate) {
      const cloudModel = `${settings.selectedModel}cloud`;
      return (
        models.find((m) => m.model === cloudModel) ||
        new Model({
          model: cloudModel,
          cloud: true,
          ollama_host: false,
        })
      );
    }

    const matchedModel =
      models.find((m) => matchesModelName(m.model, settings.selectedModel)) ||
      allAvailableModels.find((m) =>
        matchesModelName(m.model, settings.selectedModel),
      );

    if (matchedModel) {
      return matchedModel;
    }

    if (isHarmony && !isAllModelsLoading) {
      return null;
    }

    return (
      (settings.selectedModel &&
        new Model({
          model: settings.selectedModel,
          cloud: settings.selectedModel.endsWith("cloud"),
          ollama_host: false,
        })) ||
      null
    );
  }, [
    models,
    allAvailableModels,
    isAllModelsLoading,
    isHarmony,
    settings.selectedModel,
    cloudDisabled,
    recommendedModel,
  ]);

  useEffect(() => {
    if (!selectedModel) return;

    if (
      cloudDisabled &&
      settings.selectedModel?.endsWith("cloud") &&
      selectedModel.model !== settings.selectedModel
    ) {
      setSettings({ SelectedModel: selectedModel.model });
    }

    if (
      !cloudDisabled &&
      settings.turboEnabled &&
      selectedModel.model !== settings.selectedModel
    ) {
      setSettings({ SelectedModel: selectedModel.model, TurboEnabled: false });
    }
  }, [
    selectedModel,
    cloudDisabled,
    settings.selectedModel,
  ]);

  // On HarmonyOS, clear persisted SelectedModel if it no longer exists in
  // local or recommended models (e.g. after deleting a model), so chat never
  // keeps a deleted ghost model selected.
  useEffect(() => {
    if (!isHarmony || isAllModelsLoading || modelsError || !settings.selectedModel) {
      return;
    }
    const exists = allAvailableModels.some((m) =>
      matchesModelName(m.model, settings.selectedModel),
    );
    if (!exists) {
      const fallbackLocal = allAvailableModels.find(
        (m) => m.digest && !m.isCloud(),
      );
      setSettings({ SelectedModel: fallbackLocal?.model ?? "" });
    }
  }, [
    isHarmony,
    isAllModelsLoading,
    modelsError,
    allAvailableModels,
    settings.selectedModel,
    setSettings,
  ]);

  // Set model from chat history when chat data loads
  useEffect(() => {
    // Only run this effect if we have a valid currentChatId
    if (!currentChatId || currentChatId === "new") {
      return;
    }

    if (isHarmony && (isAllModelsLoading || modelsError || !settingsData)) {
      return;
    }

    if (
      chatData?.chat?.messages &&
      !isChatLoading &&
      restoredChatRef.current !== currentChatId
    ) {
      // Find the most recent model used in this chat
      const messages = [...chatData.chat.messages].reverse();
      for (const message of messages) {
        if (message.model) {
          const chatModelName = message.model;
          const chatModelAvailable =
            !isHarmony ||
            allAvailableModels.some((m) =>
              matchesModelName(m.model, chatModelName),
            );

          if (chatModelAvailable && !matchesModelName(chatModelName, settings.selectedModel)) {
            setSettings({ SelectedModel: chatModelName });
          }

          // Mark this chat as restored
          restoredChatRef.current = currentChatId;
          return;
        }
      }
      // Mark this chat as processed even if no model was found
      restoredChatRef.current = currentChatId;
    }
  }, [
    currentChatId,
    chatData,
    isChatLoading,
    isHarmony,
    isAllModelsLoading,
    modelsError,
    settingsData,
    allAvailableModels,
    settings.selectedModel,
    setSettings,
  ]);

  // On initial load, if no model is selected, set default model
  useEffect(() => {
    if (isHarmony) {
      // On a fresh install, wait for a local download instead of persisting
      // a remote recommendation. A search filter must not change the default.
      if (!settingsData || settings.selectedModel || isAllModelsLoading || modelsError) return;
      if (currentChatId && currentChatId !== "new") return;
      const local = allAvailableModels.find((m) => m.digest && !m.isCloud());
      if (local) void setSettings({ SelectedModel: local.model });
      return;
    }
    if (
      isLoading ||
      inferenceComputes.length === 0 ||
      models.length === 0 ||
      settings.selectedModel
    ) {
      return;
    }

    const defaultModel =
      models.find((m) => m.model === recommendedModel) ||
      (cloudDisabled
        ? models.find((m) => !m.isCloud())
        : models.find((m) => m.isCloud())) ||
      models.find((m) => m.digest === undefined || m.digest === "") ||
      models[0];

    if (defaultModel) {
      setSettings({ SelectedModel: defaultModel.model });
    }
  }, [
    isHarmony,
    settingsData,
    isAllModelsLoading,
    modelsError,
    allAvailableModels,
    currentChatId,
    setSettings,
    isLoading,
    inferenceComputes.length,
    models.length,
    settings.selectedModel,
    cloudDisabled,
  ]);

  // Add the selected model to the models list if it's not already there
  const allModels = useMemo(() => {
    if (!selectedModel || models.find((m) => m.model === selectedModel.model)) {
      return models;
    }

    return [...models, selectedModel];
  }, [models, selectedModel]);

  return {
    selectedModel,
    setSettings,
    models: allModels,
    loading: isLoading,
  };
}
