import { useMutation, useQueryClient } from "@tanstack/react-query";
import { clearChatSession } from "@/lib/chatSession";
import { deleteChat } from "@/api";
import { useNavigate } from "@tanstack/react-router";

export function useDeleteChat() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();

  return useMutation({
    mutationFn: (chatId: string) => deleteChat(chatId),
    onSuccess: (_, chatId) => {
      clearChatSession(chatId);
      const project = queryClient.getQueryData<{ chatId: string; id: string }>([
        "project",
      ]);
      if (project?.chatId === chatId) {
        if (project.id) void window.disconnectProject?.(project.id);
        queryClient.setQueryData(["project"], null);
      }
      queryClient.removeQueries({ queryKey: ["chatRun", chatId] });
      queryClient.removeQueries({ queryKey: ["chat", chatId] });
      // If we're currently viewing the deleted chat, navigate away
      const currentPath = window.location.pathname;
      if (currentPath === `/c/${chatId}`) {
        navigate({ to: "/c/$chatId", params: { chatId: "new" } });
      }

      queryClient.invalidateQueries({ queryKey: ["chats"] });
      queryClient.invalidateQueries({ queryKey: ["chat-organization"] });
    },
    onError: (error, chatId) => {
      console.error("Failed to delete chat:", chatId, error);
    },
  });
}
