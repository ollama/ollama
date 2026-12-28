import { useMutation, useQueryClient } from "@tanstack/react-query";
import { renameChat } from "@/api";
import { patchChatInfo } from "@/lib/chatHistory";
import { historyScope } from "./useHistoryView";

export function useRenameChat() {
  const client = useQueryClient();
  return useMutation({
    scope: historyScope,
    mutationFn: ({ chatId, title }: { chatId: string; title: string }) =>
      renameChat(chatId, title),
    onMutate: ({ chatId, title }) => patchChatInfo(client, chatId, { title }),
    onSuccess: (_, { chatId, title }) => {
      patchChatInfo(client, chatId, { title });
    },
    onError: (_, { chatId }, previous) => {
      if (previous) patchChatInfo(client, chatId, { title: previous.title });
      void client.invalidateQueries({ queryKey: ["chats"] });
    },
  });
}
