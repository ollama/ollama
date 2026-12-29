import type { ChatInfo } from "@/gotypes";
import { groupChats, chatTitle } from "./chatHistory";

export const groupLabels = {
  recent: "Recent",
  category: "Category",
  status: "Status",
  title: "Title A–Z",
};
export const statusLabels = {
  active: "In progress",
  todo: "To do",
  waiting: "On hold",
  done: "Done",
  "": "No status",
};
export type GroupBy = keyof typeof groupLabels;
export type ChatStatus = keyof typeof statusLabels;
export type Category = { id: number; name: string };
export type Assignment = { categoryId: number; status: ChatStatus };
export type HistoryView = { width: number; groupBy: GroupBy };
export interface History extends HistoryView {
  categories: Category[];
  assignments: Record<string, Assignment>;
}
export type HistoryFilters = {
  categoryId?: number;
  status?: ChatStatus;
  favorites?: boolean;
};

export const defaultHistory: History = {
  width: 264,
  groupBy: "recent",
  assignments: {},
  categories: [],
};
export function sidebarWidth(value: number, viewport: number) {
  return Math.max(220, Math.min(Math.round(value), 480, viewport - 480));
}

export const unassigned: Assignment = { categoryId: 0, status: "" };

const byName = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

export function categoryNames(history: History) {
  return new Map(history.categories.map((c) => [c.id, c.name]));
}

export function assignmentLabel(
  a: Assignment | undefined,
  names: Map<number, string>,
) {
  if (!a) return "";
  return [names.get(a.categoryId), a.status && statusLabels[a.status]]
    .filter(Boolean)
    .join(" · ");
}

export function organizeHistory(
  chats: ChatInfo[],
  history: History,
  filters: HistoryFilters,
) {
  const { groupBy, categories, assignments } = history;
  const list = chats.filter((chat) => {
    const { categoryId, status } = assignments[chat.id] ?? unassigned;
    return (
      (filters.categoryId === undefined || filters.categoryId === categoryId) &&
      (filters.status === undefined || filters.status === status) &&
      (!filters.favorites || chat.favorite)
    );
  });

  if (groupBy === "recent") {
    return groupChats(list).map((group) => ({ ...group, key: group.name }));
  }
  if (groupBy === "title") {
    list.sort((a, b) => byName.compare(chatTitle(a), chatTitle(b)));
    return list.length
      ? [{ key: "title", name: "All chats", chats: list }]
      : [];
  }

  const groups = new Map<
    number | string,
    { key: string; name: string; chats: ChatInfo[] }
  >();
  const add = (id: number | string, name: string) => {
    groups.set(id, { key: groupBy + ":" + id, name, chats: [] });
  };
  if (groupBy === "category") {
    for (const category of [...categories].sort((a, b) =>
      byName.compare(a.name, b.name),
    ))
      add(category.id, category.name);
    add(0, "Uncategorized");
  } else {
    for (const [status, name] of Object.entries(statusLabels))
      add(status, name);
  }
  for (const chat of list) {
    const a = assignments[chat.id] ?? unassigned;
    const group =
      groups.get(groupBy === "category" ? a.categoryId : a.status) ??
      groups.get(groupBy === "category" ? 0 : "");
    group?.chats.push(chat);
  }
  return [...groups.values()].filter((group) => group.chats.length);
}

// A collapsed group counts as one visible row. Hidden conversations must
// never consume the page budget and block the next category.
export function historyPage(
  groups: ReturnType<typeof organizeHistory>,
  collapsed: ReadonlySet<string>,
  limit: number,
) {
  const page = [];
  let remaining = limit;
  for (const group of groups) {
    if (remaining <= 0) return { page, hasMore: true };
    const closed = collapsed.has(group.key);
    const chats = closed ? [] : group.chats.slice(0, remaining);
    page.push({ ...group, chats, count: group.chats.length, closed });
    remaining -= closed ? 1 : chats.length;
    if (!closed && chats.length < group.chats.length)
      return { page, hasMore: true };
  }
  return { page, hasMore: false };
}

export function activeFilterLabels(
  filters: HistoryFilters,
  names: Map<number, string>,
) {
  return [
    filters.categoryId === undefined
      ? ""
      : filters.categoryId === 0
        ? "Uncategorized"
        : names.get(filters.categoryId),
    filters.status !== undefined && statusLabels[filters.status],
    filters.favorites && "Favorites",
  ]
    .filter(Boolean)
    .join(" · ");
}
