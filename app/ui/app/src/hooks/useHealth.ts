import { useQuery } from "@tanstack/react-query";
import { fetchHealth } from "@/api";

export function useHealth() {
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: (query) => (query.state.data === false ? 1500 : false),
    retry: false,
    staleTime: 5000,
  });

  return {
    isHealthy: healthQuery.data ?? false,
    isChecking: healthQuery.isLoading,
  };
}
