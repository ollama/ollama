import type { ChatAttachment, ProjectAccess } from "@/api";
import ChatForm from "./ChatForm";
import { FileUpload } from "./FileUpload";
import { DisplayStale } from "./DisplayStale";
import { DisplayLogin } from "./DisplayLogin";
import {
  useSendMessage,
  useIsStreaming,
  useDownloadProgress,
  useChatError,
  useShouldShowStaleDisplay,
  useDismissStaleModel,
} from "@/hooks/useChats";
import { useHealth } from "@/hooks/useHealth";
import { useMessageAutoscroll } from "@/hooks/useMessageAutoscroll";
import { lazy, useState, useRef, useCallback } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { useSelectedModel } from "@/hooks/useSelectedModel";
import { useHasVisionCapability } from "@/hooks/useModelCapabilities";
import { Message, type Chat as ChatData } from "@/gotypes";
import { ArrowDownIcon } from "@heroicons/react/24/outline";

const MessageList = lazy(() => import("./MessageList"));

export default function Chat({
  chatId,
  chat,
}: {
  chatId: string;
  chat?: ChatData;
}) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const chatErrorQuery = useChatError(chatId);
  const { selectedModel } = useSelectedModel();
  const hasVisionCapability = useHasVisionCapability(selectedModel?.model);
  const shouldShowStaleDisplay = useShouldShowStaleDisplay(selectedModel);
  const dismissStaleModel = useDismissStaleModel();
  const { isHealthy } = useHealth();

  const [editingMessage, setEditingMessage] = useState<{
    content: string;
    index: number;
    originalMessage: Message;
  } | null>(null);

  const chatFormCallbackRef = useRef<
    | ((
        files: Array<{ filename: string; data: Uint8Array; type?: string }>,
        errors: Array<{ filename: string; error: string }>,
      ) => void)
    | null
  >(null);

  const handleFilesReceived = useCallback(
    (
      callback: (
        files: Array<{
          filename: string;
          data: Uint8Array;
          type?: string;
        }>,
        errors: Array<{ filename: string; error: string }>,
      ) => void,
    ) => {
      chatFormCallbackRef.current = callback;
    },
    [],
  );

  const handleFilesProcessed = useCallback(
    (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }> = [],
    ) => {
      chatFormCallbackRef.current?.(files, errors);
    },
    [],
  );

  const messages = chat?.messages ?? [];
  // TODO(parthsareen): will need to consolidate when used with more tools with state
  const browserToolResult = chat?.browser_state;
  const chatError = chatErrorQuery.data;

  const isStreaming = useIsStreaming(chatId);
  const downloadProgress = useDownloadProgress(chatId);
  const isDownloadingModel = downloadProgress && !downloadProgress.done;
  const isDisabled = !isHealthy;

  const sendMessageMutation = useSendMessage(chatId);
  const {
    containerRef,
    showLatest,
    scrollToLatest,
    first,
    end,
    showEarlier,
    showLater,
  } = useMessageAutoscroll(chatId, messages);

  // Simplified submit handler - ChatForm handles all the attachment logic
  const handleChatFormSubmit = (
    message: string,
    options: {
      attachments?: ChatAttachment[];
      index?: number;
      webSearch?: boolean;
      project?: ProjectAccess;
      skill?: string;
      shareContext?: boolean;
      think?: boolean | string;
    },
  ) => {
    // Clear any existing errors when sending a new message
    sendMessageMutation.reset();
    if (chatError) {
      clearChatError();
    }

    sendMessageMutation.mutate(
      {
        message,
        attachments: options.attachments ?? [],
        index: editingMessage ? editingMessage.index : options.index,
        webSearch: options.webSearch,
        project: options.project,
        skill: options.skill,
        shareContext: options.shareContext,
        think: options.think,
        onChatEvent: (event) => {
          if (event.eventName === "chat_created" && event.chatId) {
            navigate({
              to: "/c/$chatId",
              params: {
                chatId: event.chatId,
              },
            });
          }
        },
      },
      { onSettled: sendMessageMutation.reset },
    );

    // Clear edit mode after submission
    setEditingMessage(null);
    scrollToLatest();
  };

  const handleEditMessage = useCallback(
    (content: string, index: number, originalMessage: Message) => {
      setEditingMessage({ content, index, originalMessage });
    },
    [],
  );

  const handleCancelEdit = () => {
    setEditingMessage(null);
    if (chatError) {
      clearChatError();
    }
  };

  const clearChatError = () => {
    queryClient.setQueryData(["chatError", chatId], null);
  };

  const composer = (
    <ChatForm
      onSubmit={handleChatFormSubmit}
      chatId={chatId}
      history={messages}
      sendError={chatId === "new" ? chatError : null}
      editingMessage={editingMessage}
      onCancelEdit={handleCancelEdit}
      isDisabled={isDisabled}
      isDownloadingModel={isDownloadingModel}
      onFilesReceived={handleFilesReceived}
    />
  );

  return (
    <FileUpload
      onFilesAdded={handleFilesProcessed}
      selectedModel={selectedModel}
      hasVisionCapability={hasVisionCapability}
    >
      {chatId === "new" ? (
        <main className="flex min-h-0 flex-1 flex-col overflow-y-auto px-6 pb-7">
          <div className="welcome-content w-full">{composer}</div>
        </main>
      ) : (
        <main className="relative flex min-h-0 w-full flex-1 flex-col allow-context-menu select-none">
          <section
            ref={containerRef}
            aria-label="Conversation"
            className="min-h-0 flex-1 overflow-y-auto overscroll-contain [overflow-anchor:none] pt-5"
          >
            <MessageList
              first={first}
              end={end}
              showEarlier={showEarlier}
              showLater={showLater}
              messages={messages}
              chatId={chatId}
              isStreaming={isStreaming}
              downloadProgress={downloadProgress}
              onEditMessage={handleEditMessage}
              editingMessageIndex={editingMessage?.index}
              error={chatError}
              browserToolResult={browserToolResult}
            />
          </section>

          <div className="relative z-10 shrink-0">
            {showLatest && (
              <button
                onClick={scrollToLatest}
                title="Jump to latest message"
                className="jump-latest absolute -top-12 left-1/2 flex size-9 -translate-x-1/2 items-center justify-center rounded-full border border-neutral-200 bg-white shadow-sm hover:bg-neutral-100 dark:border-white/15 dark:bg-neutral-800 dark:hover:bg-neutral-700"
              >
                <ArrowDownIcon className="size-4" />
              </button>
            )}
            {selectedModel && shouldShowStaleDisplay && (
              <div className="pb-2">
                <DisplayStale
                  model={selectedModel}
                  onDismiss={() =>
                    dismissStaleModel(selectedModel?.model || "")
                  }
                  chatId={chatId}
                  onScrollToBottom={scrollToLatest}
                />
              </div>
            )}
            {chatError && chatError.code === "cloud_unauthorized" && (
              <div className="pb-2">
                <DisplayLogin error={chatError} />
              </div>
            )}
            {composer}
          </div>
        </main>
      )}
    </FileUpload>
  );
}
