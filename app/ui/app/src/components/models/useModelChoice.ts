import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { useSettings } from "@/hooks/useSettings";

// Selecting a model only changes the composer. It doesn't load the weights
// or send any messages to a local or Cloud model.
export function useModelChoice() {
  const { settingsData, setSettings } = useSettings();
  const client = useQueryClient();
  const navigate = useNavigate();
  const change = useMutation({
    mutationFn: async (name: string) => {
      if (!settingsData)
        throw new Error("Settings aren’t ready. Please try again.");
      await setSettings({ SelectedModel: name });
      await client.refetchQueries({ queryKey: ["settings"], type: "active" });
      await navigate({
        to: "/c/$chatId",
        params: { chatId: "new" },
        mask: { to: "/" },
      });
    },
  });
  return {
    choose: change.mutate,
    busy: change.isPending || !settingsData,
    error: change.error,
  };
}
