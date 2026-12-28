import { expect, it } from "vitest";
import { messageStart, pageStart } from "./messageWindow";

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

it("includes old search hits, keeps a saved position, and clamps edits", () => {
  expect(messageStart(history, 134, "message-7")).toBe(0);
  expect(messageStart(history, 134, "message-51")).toBeLessThanOrEqual(51);
  expect(messageStart(history, 72, "message-143")).toBe(72);
  expect(messageStart(history, 72, "message--1")).toBe(72);
  expect(messageStart(history.slice(0, 8), 72, "")).toBe(0);
  expect(pageStart(Array(2000).fill({ role: "tool" }))).toBe(1984);
});
