import { useMemo } from "react";
import {
  useMutation,
  useMutationState,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { patchChatInfo } from "@/lib/chatHistory";
import { API_BASE } from "@/lib/config";
import {
  categoryNames,
  defaultHistory,
  type Assignment,
  type History,
  type HistoryFilters,
  type HistoryView,
} from "@/lib/historyView";

const historyKey = ["chat-organization"] as const;
const filtersKey = ["history-filters"] as const;
const viewKey = ["history-view"] as const;
export const historyScope = { id: "history-changes" };

async function request(
  path: string,
  method: string,
  body?: unknown,
  signal?: AbortSignal,
) {
  const response = await fetch(`${API_BASE}/api/v1/${path}`, {
    method,
    signal,
    cache: "no-store",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => undefined);
    throw new Error(
      response.status < 500 && typeof data?.error === "string"
        ? data.error
        : "Couldn’t update history. Please retry.",
    );
  }
  return response;
}

export function useHistoryView() {
  const client = useQueryClient();
  const query = useQuery<History>({
    queryKey: historyKey,
    queryFn: async ({ signal }) =>
      (await request("history", "GET", undefined, signal)).json(),
    networkMode: "always",
    staleTime: Infinity,
    retry: false,
  });
  const state = query.data ?? defaultHistory;
  const names = useMemo(() => categoryNames(state), [state]);
  // Filters follow navigation, but a fresh app session starts with every chat.
  const { data: filters } = useQuery<HistoryFilters>({
    queryKey: filtersKey,
    initialData: {},
    enabled: false,
    gcTime: Infinity,
  });
  const setFilters = (next: HistoryFilters) =>
    client.setQueryData(filtersKey, next);
  const view = useMutation({
    mutationKey: viewKey,
    scope: historyScope,
    networkMode: "always",
    mutationFn: (patch: Partial<HistoryView>) =>
      request("history", "PATCH", patch),
    onSuccess: (_, patch) => {
      client.setQueryData<History>(
        historyKey,
        (old) => old && { ...old, ...patch },
      );
    },
  });
  const pending = useMutationState({
    filters: { mutationKey: viewKey, status: "pending" },
    select: (mutation) => mutation.state.variables as Partial<HistoryView>,
  });
  const data = useMemo(
    () =>
      pending.reduce<History>((all, patch) => ({ ...all, ...patch }), state),
    [state, pending],
  );
  return {
    data,
    names,
    filters,
    setFilters,
    ready: !!query.data,
    error: query.error ?? view.error,
    retry: () => {
      if (query.error) void query.refetch();
      else if (view.variables) view.mutate(view.variables);
    },
    update: view.mutate,
  };
}
export type HistoryController = ReturnType<typeof useHistoryView>;

type HistoryEdit =
  | {
      type: "chat";
      id: string;
      details: Assignment & { title?: string; newCategory?: string };
    }
  | { type: "category"; id?: number; name: string }
  | { type: "remove"; id: number };

export function useEditHistory() {
  const client = useQueryClient();
  return useMutation({
    scope: historyScope,
    networkMode: "always",
    mutationFn: (edit: HistoryEdit) => {
      switch (edit.type) {
        case "chat":
          return request(
            `chat/${encodeURIComponent(edit.id)}/organization`,
            "PUT",
            edit.details,
          );
        case "remove":
          return request(`categories/${edit.id}`, "DELETE");
        case "category":
          return request(
            edit.id ? `categories/${edit.id}` : "categories",
            edit.id ? "PUT" : "POST",
            { name: edit.name },
          );
      }
    },
    onSuccess: async (_, edit) => {
      if (edit.type === "remove") {
        client.setQueryData<HistoryFilters>(filtersKey, (old) =>
          old?.categoryId === edit.id ? { ...old, categoryId: undefined } : old,
        );
      }
      if (edit.type === "chat" && edit.details.title) {
        patchChatInfo(client, edit.id, { title: edit.details.title });
      }
      await client.invalidateQueries({ queryKey: historyKey });
    },
  });
}
