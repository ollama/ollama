import type { MessagePage } from "./messageWindow";

// Unsent text stays in this webview session. Never store file data or edits.
const drafts = new Map<string, string>();
export const readingPositions = new Map<
  string,
  MessagePage & { top: number }
>();

export function readDraft(id: string) {
  return drafts.get(id) ?? "";
}

export function saveDraft(id: string, text: string) {
  if (text) drafts.set(id, text);
  else drafts.delete(id);
}

export function clearChatSession(id: string) {
  navigation.forget(id);
  drafts.delete(id);
  readingPositions.delete(id);
}

// WKWebView clears browser history. Remember only app routes for this session.
export class SessionNavigation {
  private entries: { path: string; chatId?: string }[] = [];
  index = -1;
  lastChatId = "new";

  get canGoForward() {
    return this.index + 1 < this.entries.length;
  }
  visit(path: string, chatId?: string) {
    if (chatId) this.lastChatId = chatId;
    const current = this.entries[this.index];
    if (current && current.path.split("?", 1)[0] === path.split("?", 1)[0]) {
      // Changing a model or a Studio tool updates the current screen in place.
      current.path = path;
      return;
    }
    this.entries.splice(this.index + 1, this.entries.length, { path, chatId });
    if (this.entries.length > 100) this.entries.shift();
    this.index = this.entries.length - 1;
  }
  move(delta: -1 | 1) {
    const destination = this.entries[this.index + delta];
    if (!destination) return;
    this.index += delta;
    return destination.path;
  }
  forget(chatId: string) {
    if (this.lastChatId === chatId) this.lastChatId = "new";
    for (let i = this.entries.length - 1; i >= 0; i--) {
      if (this.entries[i].chatId !== chatId) continue;
      this.entries.splice(i, 1);
      if (i <= this.index) this.index--;
    }
  }
}

export const navigation = new SessionNavigation();
