import {
  createContext,
  useContext,
  useState,
  useMemo,
  type ReactNode,
  type Dispatch,
  type SetStateAction,
} from "react";
import { DownloadEvent } from "@/gotypes";
import { getChat } from "@/api";
import { useQueries } from "@tanstack/react-query";

interface StreamingContextType {
  streamingChatIds: Set<string>;
  setStreamingChatIds: Dispatch<SetStateAction<Set<string>>>;
  abortControllers: Map<string, AbortController>;
  setAbortControllers: Dispatch<SetStateAction<Map<string, AbortController>>>;
  downloadProgress: Map<string, DownloadEvent>;
  setDownloadProgress: Dispatch<SetStateAction<Map<string, DownloadEvent>>>;
}

const StreamingContext = createContext<StreamingContextType | undefined>(
  undefined,
);

export function StreamingProvider({ children }: { children: ReactNode }) {
  const [streamingChatIds, setStreamingChatIds] = useState<Set<string>>(
    new Set(),
  );
  const [abortControllers, setAbortControllers] = useState<
    Map<string, AbortController>
  >(new Map());
  const [downloadProgress, setDownloadProgress] = useState<
    Map<string, DownloadEvent>
  >(new Map());

  // A background response can wait for the user to approve an edit for
  // longer than the history cache lifetime. Keep it alive without fetching.
  useQueries({
    queries: Array.from(streamingChatIds)
      .filter((id) => id !== "new")
      .map((id) => ({
        queryKey: ["chat", id],
        queryFn: () => getChat(id),
        enabled: false,
        notifyOnChangeProps: [],
      })),
  });

  const contextValue = useMemo(
    () => ({
      streamingChatIds,
      setStreamingChatIds,
      abortControllers,
      setAbortControllers,
      downloadProgress,
      setDownloadProgress,
    }),
    [streamingChatIds, abortControllers, downloadProgress],
  );

  return (
    <StreamingContext.Provider value={contextValue}>
      {children}
    </StreamingContext.Provider>
  );
}

export function useStreamingContext() {
  const context = useContext(StreamingContext);
  if (context === undefined) {
    throw new Error(
      "useStreamingContext must be used within a StreamingProvider",
    );
  }
  return context;
}
