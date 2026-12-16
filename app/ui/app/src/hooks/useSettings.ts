import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Settings } from "@/gotypes";
import { getSettings, updateSettings } from "@/api";
import { useMemo, useCallback } from "react";

// TODO(hoyyeva): remove turboEnabled when we remove Migration logic in useSelectedModel.ts
interface SettingsState {
  turboEnabled: boolean;
  webSearchEnabled: boolean;
  selectedModel: string;
  sidebarOpen: boolean;
  lastHomeView: string;
  onboardingVersion: number;
  thinkEnabled: boolean;
  thinkLevel: string;
}

// Type for partial settings updates
type SettingsUpdate = Partial<{
  TurboEnabled: boolean;
  WebSearchEnabled: boolean;
  ThinkEnabled: boolean;
  ThinkLevel: string;
  SelectedModel: string;
  SidebarOpen: boolean;
  LastHomeView: string;
  OnboardingVersion: number;
}>;

export function useSettings({
  refetchInterval,
}: { refetchInterval?: number } = {}) {
  const queryClient = useQueryClient();

  // Fetch settings with useQuery
  const { data: settingsData, error } = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
    refetchInterval,
  });

  const harmony =
    typeof window !== "undefined" && window.OLLAMA_PLATFORM === "harmonyos";
  // The API replaces a complete settings document. Multiple mounted hooks
  // must merge their changes with the result of the previous write.
  const { mutateAsync: saveSettings } = useMutation({
    scope: harmony ? { id: "harmony-settings" } : undefined,
    mutationFn: async (updates: SettingsUpdate) => {
      let current = settingsData?.settings;
      if (harmony) {
        const cached = queryClient.getQueryData<Awaited<ReturnType<typeof getSettings>>>(["settings"]);
        const latest = cached ?? await queryClient.fetchQuery({
          queryKey: ["settings"], queryFn: getSettings,
        });
        current = latest?.settings;
      }
      if (!current) return;
      if (
        harmony &&
        (Object.keys(updates) as (keyof SettingsUpdate)[]).every(
          (key) => current[key] === updates[key],
        )
      ) return;
      return updateSettings(new Settings({ ...current, ...updates }));
    },
    onSuccess: async (saved) => {
      if (!saved) return;
      if (harmony) {
        // A background GET begun before this POST can still hold the old model.
        await queryClient.cancelQueries({ queryKey: ["settings"], exact: true });
        queryClient.setQueryData(["settings"], saved);
      } else {
        queryClient.invalidateQueries({ queryKey: ["settings"] });
      }
    },
  });

  // Extract settings with defaults
  const settings: SettingsState = useMemo(
    () => ({
      turboEnabled: settingsData?.settings?.TurboEnabled ?? false,
      webSearchEnabled: settingsData?.settings?.WebSearchEnabled ?? false,
      thinkEnabled: settingsData?.settings?.ThinkEnabled ?? false,
      thinkLevel: settingsData?.settings?.ThinkLevel ?? "none",
      selectedModel: settingsData?.settings?.SelectedModel ?? "",
      sidebarOpen: settingsData?.settings?.SidebarOpen ?? false,
      lastHomeView: settingsData?.settings?.LastHomeView ?? "chat",
      onboardingVersion: settingsData?.settings?.OnboardingVersion ?? 0,
    }),
    [settingsData?.settings],
  );

  // Depending on the mutation result object here re-triggers effects on
  // every transition to pending, including the home view persistence effect.
  const setSettings = useCallback(
    async (updates: SettingsUpdate) => {
      await saveSettings(updates);
    },
    [saveSettings],
  );

  return useMemo(
    () => ({
      settings,
      settingsData: settingsData?.settings,
      error,
      setSettings,
    }),
    [settings, settingsData?.settings, error, setSettings],
  );
}
