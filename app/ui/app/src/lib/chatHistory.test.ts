import { describe, expect, it } from "vitest";
import { QueryClient } from "@tanstack/react-query";
import { ChatInfo, Chat, ChatsResponse, ChatResponse } from "@/gotypes";
import {
  filterChats,
  groupChats,
  chatTitle,
  chatExcerpt,
  patchChatInfo,
  editableChatTitle,
} from "./chatHistory";
import {
  readDraft,
  SessionNavigation,
  saveDraft,
  clearChatSession,
  readingPositions,
} from "./chatSession";

const now = new Date(2026, 11, 28, 12);
const chats = [
  new ChatInfo({
    id: "today",
    title: "Café menu",
    userExcerpt: "Write a winter menu",
    updatedAt: now,
  }),
  new ChatInfo({
    id: "yesterday",
    title: "",
    userExcerpt: "Help debug SQLite",
    updatedAt: new Date(2026, 11, 27, 23),
  }),
  new ChatInfo({
    id: "favorite",
    title: "Project",
    favorite: true,
    updatedAt: new Date(2026, 0, 1),
  }),
];

describe("chat history", () => {
  it("uses a single line when a chat has no manual title", () => {
    expect(
      editableChatTitle(new ChatInfo({ userExcerpt: "  One\r\n\tTwo  " })),
    ).toBe("One Two");
  });

  it("edits cached metadata without replacing a streamed response or refreshing old message data", () => {
    const client = new QueryClient();
    const key = ["chat", "today"];
    const draft = new ChatResponse({
      chat: {
        id: "today",
        title: "Café menu",
        messages: [{ role: "assistant", content: "partial reply" }],
      },
    });
    const list = new ChatsResponse({ chatInfos: chats });
    client.setQueryData(key, draft, { updatedAt: 123 });
    client.setQueryData(["chats"], list, { updatedAt: 126 });
    const previous = patchChatInfo(client, "today", { title: "Mise à jour" });
    patchChatInfo(client, "today", { favorite: true });
    const row = client.getQueryData<ChatsResponse>(["chats"])!.chatInfos;
    const updated = client.getQueryData<ChatResponse>(key)!.chat;
    expect(updated).toBeInstanceOf(Chat);
    expect(updated.title).toBe("Mise à jour");
    expect(updated.messages).toBe(draft.chat.messages);
    expect(row[0]).toMatchObject({ title: updated.title, favorite: true });
    expect(row[1]).toBe(list.chatInfos[1]);
    expect(previous?.title).toBe("Café menu");
    expect(client.getQueryState(key)?.dataUpdatedAt).toBe(123);
    expect(client.getQueryState(["chats"])?.dataUpdatedAt).toBe(126);
    patchChatInfo(client, "today", { title: previous!.title });
    expect(
      client.getQueryData<ChatsResponse>(["chats"])!.chatInfos[0],
    ).toMatchObject({ title: "Café menu", favorite: true });
    patchChatInfo(client, "yesterday", { title: "Another title" });
    expect(client.getQueryState(["chat", "yesterday"])).toBeUndefined();
    client.clear();
  });
  it("matches words in the title and first question without case or accents", () => {
    expect(filterChats(chats, "  WINTER cafe ")).toEqual([chats[0]]);
    expect(filterChats(chats, "SQL")).toEqual([chats[1]]);
    expect(filterChats(chats, " ")).toBe(chats);
    expect(filterChats(chats, "missing")).toEqual([]);
    expect(chatTitle(chats[1])).toBe("Help debug SQLite");
  });

  it("does not repeat the title as a subtitle or hide a real match", () => {
    expect(chatExcerpt(chats[0])).toBe("Write a winter menu");
    expect(chatExcerpt(chats[1])).toBeUndefined();
    expect(chatExcerpt(chats[0], "  CAFE   menu ")).toBeUndefined();
    expect(chatExcerpt(chats[1], "More about SQLite")).toBe(
      "More about SQLite",
    );
  });

  it("keeps favorites out of the dated groups and respects local midnight", () => {
    expect(groupChats(chats, now)).toEqual([
      { name: "Favorites", chats: [chats[2]] },
      { name: "Today", chats: [chats[0]] },
      { name: "Yesterday", chats: [chats[1]] },
    ]);
  });

  it("returns to the same conversation from settings and skips deleted chats", () => {
    const nav = new SessionNavigation();
    nav.visit("/c/new", "new");
    nav.visit("/c/work", "work");
    nav.visit("/settings");
    expect(nav.lastChatId).toBe("work");
    expect(nav.move(-1)).toBe("/c/work");
    nav.visit("/c/work", "work");
    expect(nav.canGoForward).toBe(true);
    nav.visit("/connect");
    expect(nav.canGoForward).toBe(false);
    nav.forget("work");
    expect(nav.lastChatId).toBe("new");
    expect(nav.move(-1)).toBe("/c/new");
    expect(nav.move(-1)).toBeUndefined();
  });

  it("returns from the model library to the selected Studio tool in one step", () => {
    const nav = new SessionNavigation();
    nav.visit("/c/new", "new");
    nav.visit("/studio");
    nav.visit("/studio?task=compare&model=embed");
    nav.visit("/models?task=compare");
    expect(nav.move(-1)).toBe("/studio?task=compare&model=embed");
    expect(nav.move(-1)).toBe("/c/new");
    expect(nav.move(1)).toBe("/studio?task=compare&model=embed");
  });
  it("isolates drafts and removes the reading position on deletion", () => {
    saveDraft("new", "Next question");
    saveDraft("today", "Follow-up");
    readingPositions.set("today", { first: 12, top: 42 });
    clearChatSession("today");
    expect(readDraft("today")).toBe("");
    expect(readingPositions.has("today")).toBe(false);
    expect(readDraft("new")).toBe("Next question");
    saveDraft("new", "");
    expect(readDraft("new")).toBe("");
  });
});
