import {
  useMutation,
  useMutationState,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { modelPreferences, type ModelPreferences } from "@/api";
import { catalogKey } from "@/lib/modelCatalog";
import { installedKey } from "@/lib/modelLibrary";

interface Update {
  model: string;
  patch: ModelPreferences;
}

const preferencesKey = (model: string) => ["modelPreferences", model] as const;

export function useModelPreferences(name: string) {
  const client = useQueryClient();
  const model = installedKey(catalogKey(name).replace(/:local$/, "")).replace(
    /:latest:cloud$/,
    ":cloud",
  );
  const key = preferencesKey(model);
  const query = useQuery({
    queryKey: key,
    enabled: !!model,
    queryFn: () => modelPreferences(model),
    networkMode: "always",
    staleTime: Infinity,
    retry: false,
  });

  // Serialize writes per model. Merge with the last acknowledged values when
  // a write actually starts, so a failed change never sneaks into the next one.
  const mutation = useMutation({
    mutationKey: key,
    scope: { id: "modelPreferences:" + model },
    networkMode: "always",
    mutationFn: ({ model, patch }: Update) =>
      modelPreferences(model, {
        ...client.getQueryData<ModelPreferences>(preferencesKey(model)),
        ...patch,
      }),
    onSuccess: (saved, update) => {
      client.setQueryData(preferencesKey(update.model), saved);
    },
  });
  const updates = useMutationState({
    filters: { mutationKey: ["modelPreferences"], status: "pending" },
    select: (mutation) => mutation.state.variables as Update,
  });
  const pending = updates.filter((item) => item.model === model);
  const values = pending.reduce<ModelPreferences>(
    (current, update) => ({ ...current, ...update.patch }),
    query.data ?? {},
  );

  return {
    values,
    ready: !!query.data,
    loading: !!model && query.isLoading,
    saving: pending.length > 0,
    error: query.error ?? mutation.error,
    retry: () => {
      if (query.isError) void query.refetch();
      else if (mutation.variables?.model === model)
        mutation.mutate(mutation.variables);
    },
    update: (patch: ModelPreferences) => {
      if (query.data) mutation.mutate({ model, patch });
    },
  };
}

export type ModelSettings = ReturnType<typeof useModelPreferences>;
