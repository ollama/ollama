import { useQuery, useQueryClient } from "@tanstack/react-query";
import type { ProjectAccess } from "@/api";

export type SessionProject = ProjectAccess & { chatId: string };
export function useProject(chatId: string) {
  const client = useQueryClient();
  const { data } = useQuery<SessionProject | null>({
    queryKey: ["project"],
    queryFn: () => null,
    initialData: null,
    enabled: false,
    gcTime: Infinity,
  });
  const project = data?.chatId === chatId ? data : undefined;
  function changeConnection(enabled: boolean) {
    if (data?.id) void window.disconnectProject?.(data.id);
    client.setQueryData(
      ["project"],
      enabled ? { chatId, id: "", name: "", allowEdits: false } : null,
    );
  }
  function setCodeMode(enabled: boolean) {
    if (enabled !== !!project) changeConnection(enabled);
  }
  function disconnect() {
    if (project?.id) changeConnection(true);
  }
  function updateProject(update: Partial<ProjectAccess>) {
    client.setQueryData<SessionProject | null>(["project"], (current) =>
      current?.id === project?.id && current?.chatId === chatId
        ? { ...current, ...update }
        : current,
    );
  }
  return { project, setCodeMode, disconnect, updateProject };
}
