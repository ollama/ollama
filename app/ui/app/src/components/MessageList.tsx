import { Message as MessageType, DownloadEvent, ErrorEvent } from "@/gotypes";
import React from "react";
import type { BrowserStateData } from "@/gotypes";
import Message, { ProjectResult } from "./Message";
import { projectSteps } from "@/lib/projectTools";
import { useChatRun } from "@/hooks/useChats";
import { ModelLoading } from "./ModelLoading";
import { EditRequest } from "./ProjectControls";
import Downloading from "./Downloading";
import { ErrorMessage } from "./ErrorMessage";

import { useInstalledModels } from "@/hooks/useModels";
import { studioChoices } from "@/lib/studio";

const SpeechDialog = React.lazy(() => import("./studio/SpeechDialog"));

function PageButton({
  earlier,
  onClick,
}: {
  earlier?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className={`${earlier ? "mb-5" : "mb-14"} self-center rounded-lg px-3 py-1.5 text-sm text-neutral-500 hover:bg-neutral-500/10 dark:text-neutral-400`}
      onClick={onClick}
    >
      {earlier ? "Show earlier messages" : "Show later messages"}
    </button>
  );
}

export default function MessageList({
  messages,
  first,
  end,
  showEarlier,
  showLater,
  chatId,
  isStreaming,
  downloadProgress,
  onEditMessage,
  editingMessageIndex,
  error,
  browserToolResult,
}: {
  messages: MessageType[];
  first: number;
  end?: number;
  showEarlier: () => void;
  showLater: () => void;
  chatId: string;
  isStreaming: boolean;
  downloadProgress?: DownloadEvent;
  onEditMessage?: (
    content: string,
    index: number,
    message: MessageType,
  ) => void | Promise<void>;
  editingMessageIndex?: number;
  error?: ErrorEvent | null;
  browserToolResult?: BrowserStateData;
}) {
  const run = useChatRun(chatId);
  const { data: inventory } = useInstalledModels();
  const speechModels = React.useMemo(
    () => studioChoices(inventory ?? [], "speech"),
    [inventory],
  );
  const [speech, setSpeech] = React.useState<string>();
  React.useEffect(() => {
    setSpeech(undefined);
  }, [chatId]);
  const [showDots, setShowDots] = React.useState(false);
  const isDownloadingModel = downloadProgress && !downloadProgress.done;

  React.useEffect(() => {
    let timer: number;
    if (
      isStreaming &&
      !run?.startedAt &&
      !run?.review &&
      !isDownloadingModel &&
      messages.length > 0 &&
      messages[messages.length - 1]?.role === "user"
    ) {
      timer = window.setTimeout(() => {
        setShowDots(true);
      }, 750); // Wait 750ms before showing dots
    } else {
      setShowDots(false);
    }

    return () => window.clearTimeout(timer);
  }, [isStreaming, run, isDownloadingModel, messages]);

  const lastIdx = messages.length - 1;
  const visible = React.useMemo(
    () => messages.slice(first, end),
    [messages, first, end],
  );
  const steps = React.useMemo(() => projectSteps(visible), [visible]);

  // Memoize the last tool query (web_search query or web_fetch url) at each message index
  const lastToolQueries = React.useMemo(() => {
    const queries: (string | undefined)[] = [];
    let lastQuery: string | undefined = undefined;
    for (const m of visible) {
      const toolCalls = Array.isArray(m.tool_calls)
        ? m.tool_calls
        : m?.tool_call
          ? [m.tool_call]
          : undefined;
      if (toolCalls && toolCalls.length > 0) {
        for (const tc of toolCalls) {
          const name = tc?.function?.name;
          if (name === "web_search" || name === "web_fetch") {
            try {
              const args = JSON.parse(tc.function.arguments || "{}");
              const candidate =
                typeof args.query === "string" && args.query.trim()
                  ? String(args.query).trim()
                  : typeof args.url === "string" && args.url.trim()
                    ? String(args.url).trim()
                    : "";
              if (candidate) lastQuery = candidate;
            } catch {
              /* ignored */
            }
          }
        }
      }
      queries.push(lastQuery);
    }
    return queries;
  }, [visible]);

  return (
    <div
      className="mx-auto flex max-w-[768px] flex-1 flex-col px-6 pb-2 select-text"
      data-role="message-list"
    >
      {first > 0 && <PageButton earlier onClick={showEarlier} />}
      {visible.map((message, offset) => {
        const idx = first + offset;
        if (steps.merged.has(offset)) return null;
        const call = steps.calls.get(offset);
        const lastToolQuery = lastToolQueries[offset];
        const faded =
          editingMessageIndex !== undefined && idx >= editingMessageIndex;
        return (
          <div
            key={`${idx}-${message.role}`}
            id={`message-${idx}`}
            className="chat-turn"
            data-arriving={isStreaming && idx === lastIdx ? "" : undefined}
            data-message-index={idx}
          >
            {call ? (
              <div className={faded ? "mb-2 opacity-50" : "mb-2"}>
                <ProjectResult message={message} call={call} />
              </div>
            ) : (
              <Message
                chatId={chatId}
                message={message}
                onSpeak={speechModels.length && !faded ? setSpeech : undefined}
                loadDurationMs={
                  message.loadDurationMs ??
                  (idx === lastIdx ? run?.loadDurationMs : undefined)
                }
                onEditMessage={onEditMessage}
                messageIndex={idx}
                isStreaming={isStreaming && idx === lastIdx}
                isFaded={faded}
                browserToolResult={browserToolResult}
                lastToolQuery={lastToolQuery}
              />
            )}
          </div>
        );
      })}

      {end !== undefined && <PageButton onClick={showLater} />}
      {speech && (
        <React.Suspense fallback={null}>
          <SpeechDialog
            text={speech}
            models={speechModels}
            onClose={() => setSpeech(undefined)}
          />
        </React.Suspense>
      )}
      {/* Inline error message */}
      {error && error.code !== "cloud_unauthorized" && (
        <ErrorMessage error={error} />
      )}

      {/* Indeterminate loading indicator */}
      {isStreaming && run?.startedAt && (
        <ModelLoading model={run.model} startedAt={run.startedAt} />
      )}
      {isStreaming && run?.review && (
        <EditRequest key={run.review.id} edit={run.review} />
      )}
      {showDots && !run && (
        <div className="typing-indicator flex items-center space-x-1.5 py-3 mt-2 self-start rounded-full px-4 min-w-0 bg-neutral-100 dark:bg-neutral-800 border-neutral-200 dark:border-neutral-700">
          <span /> <span /> <span />
        </div>
      )}

      {/* Downloading model */}
      {/* Only show for models larger than 1KiB */}
      {downloadProgress &&
        !downloadProgress.done &&
        downloadProgress.total > 1024 && (
          <section className="model-loading">
            <Downloading
              completed={downloadProgress?.completed || 0}
              total={downloadProgress?.total || 0}
            />
          </section>
        )}
    </div>
  );
}
