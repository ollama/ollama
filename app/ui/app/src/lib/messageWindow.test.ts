import { expect, it } from "vitest";
import { messagePage, pageEnd, pageStart } from "./messageWindow";

const history = Array.from({ length: 151 }, (_, index) => ({
  role: index % 2 ? "assistant" : "user",
}));

it("opens the most recent exchange and pages back without gaps", () => {
  expect(pageStart([])).toBe(0);
  expect(pageStart(history.slice(0, 5))).toBe(0);
  let first = pageStart(history);
  expect(first).toBe(134);
  const pages = [history.slice(first)];
  while (first) {
    const previous = pageStart(history, first);
    expect(previous).toBeLessThan(first);
    expect(history[previous].role).toBe("user");
    pages.unshift(history.slice(previous, first));
    first = previous;
  }
  expect(pages.flat()).toEqual(history);
});

it("limits both sides of an old hit even in a very long chat", () => {
  const long = Array.from({ length: 10000 }, (_, i) => history[i % 2]);
  for (const index of [0, 3, 17, 1001, 8864, 9983, 9999]) {
    const { first, end = long.length } = messagePage(long, "message-" + index);
    expect(first).toBeLessThanOrEqual(index);
    expect(end).toBeGreaterThan(index);
    expect(end - first).toBeLessThanOrEqual(18);
    expect(long[first].role).toBe("user");
    if (end < long.length) expect(long[end].role).toBe("user");
  }
});

it("pages forward from a match without gaps or duplicate turns", () => {
  const { first, end: initialEnd } = messagePage(history, "message-51");
  let end = initialEnd;
  expect(end).toBeDefined();
  const shown = history.slice(first, end);
  while (end !== undefined) {
    const next = pageEnd(history, end);
    if (next !== undefined) expect(next).toBeGreaterThan(end);
    shown.push(...history.slice(end, next));
    end = next;
  }
  expect(shown).toEqual(history.slice(first));
});

it("restores both edges, prioritizes new hits and clamps edits", () => {
  const saved = { first: 72, end: 90 };
  expect(messagePage(history, "", saved)).toEqual(saved);
  expect(messagePage(history, "message-143", saved)).toEqual({ first: 134 });
  expect(messagePage(history, "message--1", saved)).toEqual(saved);
  expect(messagePage(history, "message-999", saved)).toEqual(saved);
  expect(messagePage(history.slice(0, 8), "", saved)).toEqual({ first: 0 });
  expect(messagePage(history.slice(0, 90), "", saved)).toEqual({ first: 74 });
  expect(messagePage([], "message-0")).toEqual({ first: 0 });
});

it("bounds paging in a long sequence of tools without a user turn", () => {
  const tools = Array(2000).fill({ role: "tool" });
  expect(pageStart(tools)).toBe(1984);
  expect(pageEnd(tools, 25)).toBe(41);
  expect(messagePage(tools, "message-834")).toEqual({ first: 826, end: 842 });
});
