import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPage } from "./page.js";

const vite = await loadPage();
document.addEventListener = () => {};
const { matchesIn } = await vite.ssrLoadModule("/src/Find.tsx");

// Supply the visible text nodes in document order, as the tree walker does.
globalThis.NodeFilter = { SHOW_TEXT: 4 };
document.createTreeWalker = (nodes) => {
  const iter = nodes.values();
  return { nextNode: () => iter.next().value };
};

function block(tag, ...pieces) {
  const container = {};
  return pieces.map((data) => ({
    data,
    length: data.length,
    parentElement: {
      closest: (selector) =>
        selector.split(/,\s*/).includes(tag) ? container : null,
    },
  }));
}

test("Find spans inline formatting within a block", () => {
  for (const tag of ["p", "li", "h2", "td", "pre"]) {
    const nodes = block(tag, "Now press ", "Enter", " to send.");
    assert.deepEqual(matchesIn(nodes, "Press Enter to"), [
      { start: [nodes[0], 4], end: [nodes[2], 3] },
    ]);
  }
});

test("Find keeps separate paragraphs, list items and table cells apart", () => {
  for (const tag of ["p", "li", "td"]) {
    const nodes = [...block(tag, "first"), ...block(tag, "second")];
    assert.deepEqual(matchesIn(nodes, "firstsecond"), []);
  }
});

test("Find uses the original offsets when lowercasing expands a letter", () => {
  const plain = block("p", "İstanbul Berlin today");
  assert.deepEqual(matchesIn(plain, "berlin"), [
    { start: [plain[0], 9], end: [plain[0], 15] },
  ]);

  for (const suffix of [[], [" today"]]) {
    const nodes = block("p", "İstanbul ", "Berlin", ...suffix);
    assert.deepEqual(matchesIn(nodes, "berlin"), [
      { start: [nodes[1], 0], end: [nodes[1], 6] },
    ]);
    assert.deepEqual(matchesIn(nodes, "İstanbul Berlin"), [
      { start: [nodes[0], 0], end: [nodes[1], 6] },
    ]);
  }
});
