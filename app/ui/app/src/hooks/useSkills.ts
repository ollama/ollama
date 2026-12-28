import { useQuery } from "@tanstack/react-query";
import { listSkills } from "@/api";

export function useSkills(enabled: boolean) {
  return useQuery({
    queryKey: ["skills"],
    queryFn: ({ signal }) => listSkills(signal),
    enabled,
    staleTime: 60000,
    retry: false,
    refetchOnWindowFocus: false,
  });
}
