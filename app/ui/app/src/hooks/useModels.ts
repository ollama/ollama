import { useQuery } from "@tanstack/react-query";
import { Model } from "@/gotypes";
import { getInstalledModels } from "@/api";
import { useMemo } from "react";
import { useCloudStatus } from "./useCloudStatus";
import { useFeaturedModels } from "./useFeaturedModels";

export function useInstalledModels() {
  return useQuery<Model[], Error>({
    queryKey: ["models", ""],
    queryFn: getInstalledModels,
    gcTime: 10 * 60 * 1000,
    networkMode: "always",
    retry: 3,
    retryDelay: (attemptIndex) => Math.min(100 * 2 ** attemptIndex, 5000),
    refetchOnWindowFocus: true,
    staleTime: 15_000,
  });
}

export function useModels() {
  const { cloudDisabled } = useCloudStatus();
  const { data: recommendations, isLoading: recommendationsLoading } =
    useFeaturedModels();
  const localQuery = useInstalledModels();
  const allModels = useMemo(() => {
    const local = (localQuery.data || []).filter(
      (model) => model.chat !== false,
    );
    const featured = (recommendations || []).map((r) => r.model);
    const featuredSet = new Set(featured);

    // Recommended models first (using the local copy when downloaded),
    // then everything else from /api/tags in tags order.
    const recommended = featured.map(
      (name) =>
        local.find((m) => m.model === name) || new Model({ model: name }),
    );
    const rest = local.filter((m) => !featuredSet.has(m.model));
    const merged = [...recommended, ...rest];

    const visible = cloudDisabled ? merged.filter((m) => !m.isCloud()) : merged;
    return visible;
  }, [localQuery.data, cloudDisabled, recommendations]);

  return {
    ...localQuery,
    data: allModels,
    isLoading: localQuery.isLoading || recommendationsLoading,
  };
}

export function useRefetchModels() {
  const { refetch } = useModels();
  return refetch;
}
