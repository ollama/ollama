import { createContext } from "react";
import type { QueryClient } from "@tanstack/react-query";
import {
  Chat,
  type ChatInfo,
  type ChatsResponse,
  type ChatResponse,
} from "@/gotypes";

export const OpenChatSearch = createContext<() => void>(() => {});

export function chatTitle(chat: ChatInfo) {
  return (
    chat.title?.trim() ||
    chat.userExcerpt?.trim() ||
    chat.createdAt.toLocaleString()
  );
}

export function editableChatTitle(chat: ChatInfo) {
  return chatTitle(chat).replace(/[\r\n\t]+/g, " ");
}

// Keep the two views of a chat in sync without replacing an in-progress
// reply, decoding attachments again or fetching a background conversation.
export function patchChatInfo(
  client: QueryClient,
  id: string,
  changes: Pick<ChatInfo, "favorite"> | Pick<ChatInfo, "title">,
) {
  const listKey = ["chats"];
  const list = client.getQueryData<ChatsResponse>(listKey);
  const target = list?.chatInfos?.find((chat) => chat.id === id);
  const changed =
    "title" in changes
      ? target?.title !== changes.title
      : target?.favorite !== changes.favorite;
  if (list && target && changed) {
    client.setQueryData(
      listKey,
      {
        ...list,
        chatInfos: list.chatInfos.map((chat) =>
          chat === target ? { ...chat, ...changes } : chat,
        ),
      },
      { updatedAt: client.getQueryState(listKey)?.dataUpdatedAt },
    );
  }
  if ("title" in changes) {
    const key = ["chat", id];
    const record = client.getQueryData<ChatResponse>(key);
    if (record?.chat?.id === id && record.chat.title !== changes.title) {
      client.setQueryData(
        key,
        {
          ...record,
          chat: Object.assign(new Chat(), record.chat, changes),
        },
        { updatedAt: client.getQueryState(key)?.dataUpdatedAt },
      );
    }
  }
  return target;
}

function normalized(text: string) {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

export function chatExcerpt(chat: ChatInfo, match?: string) {
  const excerpt = (match || chat.userExcerpt)?.trim();
  if (!excerpt) return;
  const comparable = (text: string) => normalized(text).replace(/\s+/g, " ");
  if (comparable(excerpt) !== comparable(chatTitle(chat))) return excerpt;
}

export function filterChats(
  chats: ChatInfo[],
  query: string,
  extra?: (chat: ChatInfo) => string,
) {
  const words = normalized(query).trim().split(/\s+/);
  if (!words[0]) return chats;
  return chats.filter((chat) => {
    const text = normalized(
      `${chat.title || ""} ${chat.userExcerpt || ""} ${extra?.(chat) ?? ""}`,
    );
    return words.every((word) => text.includes(word));
  });
}

export function groupChats(chats: ChatInfo[], now = new Date()) {
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const yesterday = new Date(today);
  yesterday.setDate(today.getDate() - 1);
  const week = new Date(today);
  week.setDate(today.getDate() - 6);
  const groups = [
    "Favorites",
    "Today",
    "Yesterday",
    "Previous 7 days",
    "Older",
  ].map((name) => ({ name, chats: [] as ChatInfo[] }));
  for (const chat of chats) {
    const date = chat.updatedAt;
    const index = chat.favorite
      ? 0
      : date >= today
        ? 1
        : date >= yesterday
          ? 2
          : date >= week
            ? 3
            : 4;
    groups[index].chats.push(chat);
  }
  return groups.filter((group) => group.chats.length);
}

const time = new Intl.DateTimeFormat(undefined, {
  hour: "numeric",
  minute: "2-digit",
});
const date = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
});

export function chatDate(updated: Date) {
  const now = new Date();
  if (updated.toDateString() === now.toDateString())
    return time.format(updated);
  return updated.getFullYear() === now.getFullYear()
    ? date.format(updated)
    : updated.toLocaleDateString();
}
