import { QueryClient } from "@tanstack/react-query";

export const queryClient = new QueryClient({
  defaultOptions: {
    mutations: { networkMode: "always" },
    queries: { networkMode: "always" },
  },
});

// Chat bodies can be much larger than the list of titles. Keep a short
// back/forward cache. StreamingProvider retains active responses.
queryClient.setQueryDefaults(["chat"], { gcTime: 20_000, staleTime: 15_000 });
