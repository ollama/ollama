import { useQuery } from "@tanstack/react-query";
import { getRunningModels } from "@/api";
import { findRunningModel } from "@/lib/modelCatalog";

// The engine reports all loaded models in one request. Only poll while a
// local response is waiting for its model to enter memory.
export function useRunningModels(enabled = true, waitingFor?: string) {
  return useQuery({
    queryKey: ["runningModels"],
    networkMode: "always",
    queryFn: ({ signal }) => getRunningModels(signal),
    enabled,
    retry: false,
    staleTime: waitingFor ? 0 : 3000,
    refetchOnWindowFocus: false,
    refetchInterval: (query) =>
      enabled &&
      waitingFor &&
      !query.state.error &&
      !findRunningModel(query.state.data, waitingFor)
        ? 1500
        : false,
    gcTime: 60000,
  });
}

export function useRunningModel(
  name: string,
  enabled: boolean,
  waiting = false,
) {
  const { data, isError, isFetchedAfterMount } = useRunningModels(
    !!name && enabled,
    waiting ? name : undefined,
  );
  return { data: findRunningModel(data, name), isError, isFetchedAfterMount };
}
