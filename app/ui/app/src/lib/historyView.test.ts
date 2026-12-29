import { describe, expect, it } from "vitest";
import { ChatInfo } from "@/gotypes";
import { filterChats } from "./chatHistory";
import {
  activeFilterLabels,
  assignmentLabel,
  categoryNames,
  defaultHistory,
  organizeHistory,
  historyPage,
  type History,
} from "./historyView";

const chats = [
  new ChatInfo({
    id: "a",
    title: "Version 10",
    updatedAt: new Date(),
    favorite: true,
  }),
  new ChatInfo({ id: "b", title: "Version 2", updatedAt: new Date() }),
  new ChatInfo({
    id: "c",
    title: "",
    userExcerpt: "A test",
    updatedAt: new Date(),
  }),
  new ChatInfo({ id: "d", title: "Other task", updatedAt: new Date() }),
];
const history: History = {
  ...defaultHistory,
  groupBy: "category",
  categories: [
    { id: 7, name: "Voyages" },
    { id: 4, name: "Café" },
    { id: 8, name: "Uncategorized" },
  ],
  assignments: {
    a: { categoryId: 4, status: "active" },
    b: { categoryId: 7, status: "active" },
    c: { categoryId: 8, status: "done" },
  },
};
describe("chat organization", () => {
  it("sorts categories and keeps favorites and identically named groups reachable once", () => {
    const groups = organizeHistory(chats, history, {});
    expect(groups.map((g) => g.name)).toEqual([
      "Café",
      "Uncategorized",
      "Voyages",
      "Uncategorized",
    ]);
    expect(new Set(groups.map((g) => g.key)).size).toBe(4);
    expect(groups.flatMap((g) => g.chats.map((c) => c.id))).toEqual([
      "a",
      "c",
      "b",
      "d",
    ]);
  });
  it("keeps recent order within a status and groups missing assignments separately", () => {
    expect(
      organizeHistory(chats, { ...history, groupBy: "status" }, {}).map((g) => [
        g.name,
        g.chats.map((c) => c.id),
      ]),
    ).toEqual([
      ["In progress", ["a", "b"]],
      ["Done", ["c"]],
      ["No status", ["d"]],
    ]);
  });
  it("filters by category, status and favorite together, including unassigned", () => {
    const filters = {
      categoryId: 4,
      status: "active",
      favorites: true,
    } as const;
    expect(organizeHistory(chats, history, filters)[0].chats).toEqual([
      chats[0],
    ]);
    expect(
      organizeHistory(chats, history, { ...filters, categoryId: 7 }),
    ).toEqual([]);
    expect(
      organizeHistory(chats, history, { categoryId: 0, status: "" })[0].chats,
    ).toEqual([chats[3]]);
    expect(activeFilterLabels(filters, categoryNames(history))).toBe(
      "Café · In progress · Favorites",
    );
  });
  it("pages only visible rows when an entire group is collapsed", () => {
    const groups = organizeHistory(
      chats,
      { ...history, groupBy: "status" },
      {},
    );
    expect(historyPage(groups, new Set(), 1)).toMatchObject({
      page: [{ count: 2, chats: [chats[0]] }],
      hasMore: true,
    });
    const hidden = new Set([groups[0].key]);
    const preview = historyPage(groups, hidden, 2);
    expect(preview.hasMore).toBe(true);
    expect(preview.page.map((g) => g.chats.map((c) => c.id))).toEqual([
      [],
      ["c"],
    ]);
    expect(historyPage(groups, hidden, 3).hasMore).toBe(false);
  });
  it("extends a full page of favorites without duplicating or losing later chats", () => {
    const many = Array.from(
      { length: 200 },
      (_, i) =>
        new ChatInfo({
          id: String(i),
          updatedAt: new Date(),
          favorite: i < 24,
        }),
    );
    const groups = organizeHistory(many, defaultHistory, {});
    for (const limit of [24, 48, 96, 192, 216]) {
      const { page, hasMore } = historyPage(groups, new Set(), limit);
      expect(page.flatMap((group) => group.chats)).toEqual(
        many.slice(0, limit),
      );
      expect(hasMore).toBe(limit < many.length);
    }
  });
  it("does not mutate the source order when sorting alphabetically", () => {
    const sorted = organizeHistory(chats, { ...history, groupBy: "title" }, {});
    expect(sorted[0].chats.map((c) => c.id)).toEqual(["c", "d", "b", "a"]);
    expect(chats.map((c) => c.id)).toEqual(["a", "b", "c", "d"]);
  });
  it("includes accented categories and status names in local search", () => {
    const names = categoryNames(history);
    expect(
      filterChats(chats, "cafe version progress", (chat) =>
        assignmentLabel(history.assignments[chat.id], names),
      ),
    ).toEqual([chats[0]]);
  });
});
