import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  getChats,
  getChat,
  sendMessage,
  type ChatEventUnion,
  type ChatAttachment,
  type ProjectAccess,
  type EditReview,
} from "../api";
import { Chat, ErrorEvent, Model } from "@/gotypes";
import { Message } from "@/gotypes";
import type { SessionProject } from "./useProject";
import { useSelectedModel } from "./useSelectedModel";
import { saveDraft } from "@/lib/chatSession";
import { createReplyBatcher } from "./useQueryBatcher";
import { useRefetchModels } from "./useModels";
import { useStreamingContext } from "@/contexts/StreamingContext";
import { getModelCapabilities } from "@/api";
import { useCloudStatus } from "./useCloudStatus";

export const useChats = () => {
  return useQuery({
    queryKey: ["chats"],
    queryFn: getChats,
    staleTime: 15_000,
  });
};

export const useChat = (chatId: string) => {
  const queryClient = useQueryClient();
  const { streamingChatIds } = useStreamingContext();

  return useQuery({
    queryKey: ["chat", chatId],
    queryFn: async () => {
      // Check if we have optimistic data and this chat is currently streaming
      const existingData = queryClient.getQueryData<{ chat: Chat }>([
        "chat",
        chatId,
      ]);
      const isStreaming = streamingChatIds.has(chatId);

      const response = await getChat(chatId);

      // If we have existing optimistic data with more messages than the server
      // and this chat is currently streaming, preserve the optimistic data
      if (existingData && isStreaming) {
        const existingCount = existingData.chat.messages?.length || 0;
        const serverCount = response.chat?.messages?.length || 0;

        if (existingCount > serverCount) {
          return existingData;
        }
      }
      return response;
    },
    enabled: !!chatId && chatId !== "new",
    refetchOnWindowFocus: !streamingChatIds.has(chatId),
    refetchOnMount: !streamingChatIds.has(chatId),
  });
};

export const useStaleModels = () => {
  return useQuery({
    queryKey: ["staleModels"],
    queryFn: () => new Map<string, boolean>(),
    initialData: new Map<string, boolean>(),
    staleTime: Infinity,
    gcTime: Infinity,
  });
};

export const useDismissedStaleModels = () => {
  return useQuery({
    queryKey: ["dismissedStaleModels"],
    queryFn: () => new Set<string>(),
    initialData: new Set<string>(),
    staleTime: Infinity,
    gcTime: Infinity,
  });
};

export const useChatError = (chatId: string) => {
  return useQuery({
    queryKey: ["chatError", chatId],
    queryFn: () => null as ErrorEvent | null,
    initialData: null,
    staleTime: Infinity,
    gcTime: 1000 * 60 * 5, // Keep in cache for 5 minutes
  });
};

export const useIsStreaming = (chatId: string) => {
  const { streamingChatIds } = useStreamingContext();
  return streamingChatIds.has(chatId);
};

export const useDownloadProgress = (chatId: string) => {
  const { downloadProgress } = useStreamingContext();
  return downloadProgress.get(chatId);
};

export const useIsModelStale = (modelName: string) => {
  const { data: staleModels } = useStaleModels();
  return staleModels?.get(modelName) || false;
};

export const useShouldShowStaleDisplay = (model: Model | null) => {
  const isStale = useIsModelStale(model?.model || "");
  const { data: dismissedModels } = useDismissedStaleModels();
  const { cloudDisabled } = useCloudStatus();

  if (model?.isCloud() && !cloudDisabled) {
    return false;
  }

  return isStale && !dismissedModels?.has(model?.model || "");
};

export const useDismissStaleModel = () => {
  const queryClient = useQueryClient();
  const refetchModels = useRefetchModels();

  return (modelName: string) => {
    const currentDismissedModels =
      queryClient.getQueryData<Set<string>>(["dismissedStaleModels"]) ||
      new Set();
    const newSet = new Set(currentDismissedModels);
    newSet.add(modelName);
    queryClient.setQueryData(["dismissedStaleModels"], newSet);

    refetchModels();
  };
};

export interface ChatRun {
  model: string;
  startedAt?: number;
  review?: EditReview;
  loadDurationMs?: number;
  promptTokens?: number;
  outputTokens?: number;
}

export function useChatRun(chatId: string) {
  return useQuery<ChatRun | null>({
    queryKey: ["chatRun", chatId],
    queryFn: () => null,
    enabled: false,
    initialData: null,
  }).data;
}

export const useSendMessage = (chatId: string) => {
  const queryClient = useQueryClient();
  const { selectedModel } = useSelectedModel();
  const { setStreamingChatIds, setAbortControllers, setDownloadProgress } =
    useStreamingContext();

  const cleanupStreaming = (id: string) => {
    setStreamingChatIds((prev: Set<string>) => {
      const newSet = new Set(prev);
      newSet.delete(id);
      return newSet;
    });
    setAbortControllers((prev) => {
      const newMap = new Map(prev);
      newMap.delete(id);
      return newMap;
    });
    setDownloadProgress((prev) => {
      const newMap = new Map(prev);
      newMap.delete(id);
      return newMap;
    });
  };

  return useMutation({
    mutationKey: ["sendMessage", chatId],
    gcTime: 10_000,
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["chats"] }),
    onError: (error) => {
      console.error("error mutating sendMessage", error);
      queryClient.setQueryData(
        ["chatError", chatId],
        new ErrorEvent({
          eventName: "error",
          error: error.message || "Couldn’t send this message.",
        }),
      );
    },
    mutationFn: async ({
      message,
      attachments,
      index,
      webSearch,
      project,
      skill,
      shareContext,
      forceUpdate,
      think,
      onChatEvent,
    }: {
      message: string;
      attachments?: ChatAttachment[];
      index?: number;
      webSearch?: boolean;
      project?: ProjectAccess;
      skill?: string;
      shareContext?: boolean;
      forceUpdate?: boolean;
      think?: boolean | string;
      onChatEvent?: (event: ChatEventUnion) => void;
    }) => {
      queryClient.setQueryData(["chatRun", chatId], null);
      if (!selectedModel) throw new Error("No model selected");
      setStreamingChatIds((prev) => new Set(prev).add(chatId));
      if (chatId !== "new") {
        queryClient.cancelQueries({ queryKey: ["chat", chatId] });

        // Only add optimistic message for non-empty messages
        if (message.trim() !== "") {
          // Optimistically add the user message
          queryClient.setQueryData(
            ["chat", chatId],
            (old: { chat: Chat } | undefined) => {
              if (!old) return old;

              const newMessage = new Message({
                role: "user",
                content: message,
                projectName: project?.name,
                skillName: skill,
                attachments: attachments,
              });

              let messages = old.chat.messages || [];

              // If editing a message (index provided), truncate messages array
              if (
                index !== undefined &&
                index >= 0 &&
                index < messages.length
              ) {
                messages = messages.slice(0, index);
              }

              return {
                ...old,
                chat: new Chat({
                  ...old.chat,
                  messages: [...messages, newMessage],
                }),
              };
            },
          );
        }
      }

      const effectiveModel = new Model({
        model: selectedModel.model,
        digest: selectedModel.digest,
        modified_at: selectedModel.modified_at,
      });

      const abortController = new AbortController();
      setAbortControllers((prev) => {
        const newMap = new Map(prev);
        newMap.set(chatId, abortController);
        return newMap;
      });

      const events = sendMessage(
        chatId,
        message,
        effectiveModel,
        attachments,
        abortController.signal,
        index,
        webSearch,
        project,
        forceUpdate,
        think,
        skill,
        shareContext,
      );
      let currentChatId = chatId;
      let isCancelled = false;
      let waiting = false;
      const updateRun = (data: Partial<ChatRun> | null) => {
        queryClient.setQueryData(
          ["chatRun", currentChatId],
          data && { model: effectiveModel.model, ...data },
        );
      };

      // Listen for abort signal to set cancelled flag
      abortController.signal.addEventListener("abort", () => {
        isCancelled = true;
      });

      const createBatch = (id: string) =>
        createReplyBatcher(queryClient, id, effectiveModel.model);
      let batcher = createBatch(currentChatId);

      try {
        for await (const event of events) {
          // If cancelled, continue draining the stream but don't update UI
          if (isCancelled) {
            continue;
          }

          if (waiting && event.eventName !== "loading") {
            waiting = false;
            updateRun(null);
          }
          // Commit buffered text before a tool or terminal event changes the cache.
          if (
            event.eventName !== "chat" &&
            event.eventName !== "thinking" &&
            event.eventName !== "assistant_with_tools"
          ) {
            batcher.flushBatch();
          }
          switch (event.eventName) {
            case "loading":
              waiting = true;
              updateRun({ startedAt: Date.now() });
              break;
            case "edit_review":
              waiting = true;
              updateRun({ review: event.edit });
              break;
            case "chat":
            case "thinking":
            case "assistant_with_tools":
              batcher.push(event);
              break;
            case "tool_call": {
              // Handle tool call events - these are now mostly handled by assistant_with_tools
              // but kept for backward compatibility, potentially still good for normal tool calling models
              queryClient.setQueryData(
                ["chat", currentChatId],
                (old: { chat: Chat } | undefined) => {
                  if (!old) return old;

                  const existingMessages = old.chat.messages || [];
                  const newMessages = [...existingMessages];

                  // Add tool call message
                  if (event.toolCall) {
                    newMessages.push(
                      new Message({
                        role: "tool",
                        content: `Tool ${event.toolCall.function.name} called`,
                        tool_calls: [event.toolCall],
                        thinkingTimeStart: event.thinkingTimeStart,
                        thinkingTimeEnd: event.thinkingTimeEnd,
                      }),
                    );
                  }

                  return {
                    ...old,
                    chat: Object.assign(new Chat(), old.chat, {
                      messages: newMessages,
                    }),
                  };
                },
              );
              break;
            }
            case "tool_result": {
              // Handle tool result events
              queryClient.setQueryData(
                ["chat", currentChatId],
                (old: { chat: Chat } | undefined) => {
                  if (!old) return old;

                  const existingMessages = old.chat.messages || [];
                  const newMessages = [...existingMessages];

                  newMessages.push(
                    Object.assign(
                      new Message({
                        role: "tool",
                        content: event.content,
                        thinkingTimeStart: event.thinkingTimeStart,
                        thinkingTimeEnd: event.thinkingTimeEnd,
                      }),
                      {
                        tool_result: event.toolResultData,
                        ...(event.toolName
                          ? { tool_name: event.toolName }
                          : {}),
                      },
                    ),
                  );

                  return {
                    ...old,
                    chat: Object.assign(new Chat(), old.chat, {
                      messages: newMessages,
                      browser_state: event.toolState ?? old.chat.browser_state,
                    }),
                  };
                },
              );
              break;
            }
            case "download": {
              setDownloadProgress((prev) => {
                const newMap = new Map(prev);
                newMap.set(currentChatId, event);
                return newMap;
              });

              if (event.done && selectedModel) {
                const currentStaleModels =
                  queryClient.getQueryData<Map<string, boolean>>([
                    "staleModels",
                  ]) || new Map();
                const newStaleMap = new Map(currentStaleModels);
                newStaleMap.delete(selectedModel.model);
                queryClient.setQueryData(["staleModels"], newStaleMap);

                queryClient.invalidateQueries({ queryKey: ["models"] });

                // Fetch fresh capabilities for the downloaded model
                getModelCapabilities(selectedModel.model)
                  .then((capabilities) => {
                    queryClient.setQueryData(
                      ["modelCapabilities", selectedModel.model],
                      capabilities,
                    );
                  })
                  .catch((error) => {
                    console.error(
                      "Failed to fetch capabilities after download:",
                      error,
                    );
                    queryClient.invalidateQueries({
                      queryKey: ["modelCapabilities", selectedModel.model],
                    });
                  });
              }
              break;
            }
            case "error": {
              // Set error using separate React Query cache
              queryClient.setQueryData(
                ["chatError", currentChatId],
                event as ErrorEvent,
              );
              break;
            }
            case "done":
              updateRun({
                loadDurationMs: event.loadDurationMs,
                promptTokens: event.promptTokens,
                outputTokens: event.outputTokens,
              });
              break;
            case "chat_created": {
              if (!event.chatId) break;
              const newId = event.chatId;
              saveDraft(chatId, "");
              if (project)
                queryClient.setQueryData<SessionProject | null>(
                  ["project"],
                  (current) =>
                    current?.chatId === chatId && current.id === project.id
                      ? { ...project, chatId: newId }
                      : current,
                );
              setStreamingChatIds((prev: Set<string>) => {
                const newSet = new Set(prev);
                newSet.delete(chatId);
                newSet.add(newId);
                return newSet;
              });
              setAbortControllers((prev) => {
                const newMap = new Map(prev);
                const controller = newMap.get(chatId);
                if (controller) {
                  newMap.delete(chatId);
                  newMap.set(newId, controller);
                }
                return newMap;
              });

              // Flush current batcher and create new one for the new chat ID
              batcher.flushBatch();
              currentChatId = newId;
              batcher = createBatch(newId);

              // Create initial chat data for the new chat
              queryClient.setQueryData(["chat", newId], {
                chat: new Chat({
                  id: newId,
                  model: effectiveModel.model,
                  messages: [
                    new Message({
                      role: "user",
                      content: message,
                      projectName: project?.name,
                      skillName: skill,
                      attachments: attachments,
                    }),
                  ],
                }),
              });

              // Cancel the old "new" chat query if it exists
              if (chatId === "new") {
                queryClient.cancelQueries({ queryKey: ["chat", "new"] });
              }

              // Invalidate chats list to include the new chat
              queryClient.invalidateQueries({ queryKey: ["chats"] });
              break;
            }
          }
          onChatEvent?.(event);
        }
      } finally {
        batcher.flushBatch();
        if (!isCancelled) cleanupStreaming(currentChatId);
        if (currentChatId !== "new") {
          void queryClient.invalidateQueries({
            queryKey: ["chat", currentChatId],
          });
        }
      }
    },
  });
};

export const useCancelMessage = () => {
  const {
    abortControllers,
    setStreamingChatIds,
    setAbortControllers,
    setDownloadProgress,
  } = useStreamingContext();

  return (chatId: string) => {
    const controller = abortControllers.get(chatId);
    if (controller) {
      controller.abort();
      setStreamingChatIds(
        (prev) => new Set([...prev].filter((id) => id !== chatId)),
      );
      setAbortControllers((prev) => {
        const newMap = new Map(prev);
        newMap.delete(chatId);
        return newMap;
      });
      setDownloadProgress((prev) => {
        const newMap = new Map(prev);
        newMap.delete(chatId);
        return newMap;
      });
    }
  };
};
