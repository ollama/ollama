import { createFileRoute, redirect } from "@tanstack/react-router";
import { useChat } from "@/hooks/useChats";
import Chat from "@/components/Chat";
import { getChat } from "@/api";
import { AppLayout } from "@/components/AppSidebar";
import { Suspense, useEffect } from "react";
import { useSettings } from "@/hooks/useSettings";

export const Route = createFileRoute("/c/$chatId")({
  component: RouteComponent,
  beforeLoad: ({ params }) => {
    if (params.chatId === "launch") {
      throw redirect({
        to: "/c/$chatId",
        params: { chatId: "new" },
        mask: { to: "/" },
      });
    }
  },
  loader: async ({ context, params }) => {
    if (
      params.chatId !== "new" &&
      !context.queryClient.getQueryData(["chat", params.chatId])
    ) {
      void context.queryClient.prefetchQuery({
        queryKey: ["chat", params.chatId],
        queryFn: () => getChat(params.chatId),
      });
    }
  },
});

function RouteComponent() {
  const { chatId } = Route.useParams();
  const { settingsData, setSettings } = useSettings();

  useEffect(() => {
    if (!settingsData) {
      return;
    }

    if (settingsData.LastHomeView === "chat") {
      return;
    }

    setSettings({ LastHomeView: "chat" }).catch(() => {
      // Best effort persistence for home view preference.
    });
  }, [chatId, settingsData, setSettings]);

  return (
    <AppLayout current="chat" chatId={chatId}>
      <ChatContent key={chatId} chatId={chatId} />
    </AppLayout>
  );
}

function ChatContent({ chatId }: { chatId: string }) {
  const { data, isLoading, error, refetch } = useChat(
    chatId === "new" ? "" : chatId,
  );
  if (chatId === "new" || data?.chat?.id)
    return (
      <Suspense
        fallback={
          <div className="m-auto text-sm text-neutral-500" role="status">
            Loading chat…
          </div>
        }
      >
        <Chat chatId={chatId} chat={data?.chat} />
      </Suspense>
    );
  return (
    <div className="m-auto text-sm text-neutral-500" role="status">
      {isLoading ? (
        "Loading chat…"
      ) : error ? (
        <button onClick={() => void refetch()}>
          Couldn’t load chat. Retry
        </button>
      ) : (
        "Chat not found"
      )}
    </div>
  );
}
