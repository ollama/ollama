import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPage } from "./page.js";

const vite = await loadPage();
document.addEventListener = () => {};
const { joined } = await vite.ssrLoadModule("/src/Find.tsx");

// Like a DOMRect, the edges follow changes to x and width.
function rect(x, width, top = 0) {
  return {
    x,
    top,
    width,
    height: 16,
    get left() {
      return this.x;
    },
    get right() {
      return this.x + this.width;
    },
  };
}

const edges = (...rects) => joined(rects).map((r) => [r.left, r.right]);

test("a find mark covers adjacent code tokens in either direction", () => {
  assert.deepEqual(edges(rect(0, 30), rect(30, 10)), [[0, 40]]);
  assert.deepEqual(edges(rect(10, 30), rect(0, 10)), [[0, 40]]);
  assert.deepEqual(edges(rect(10, 30), rect(5, 20), rect(8, 2)), [[5, 40]]);
});

test("a partial match in bidirectional text can leave a gap", () => {
  assert.deepEqual(edges(rect(30, 10), rect(0, 20)), [
    [30, 40],
    [0, 20],
  ]);
  assert.equal(joined([rect(10, 30), rect(0, 10, 16)]).length, 2);
});
