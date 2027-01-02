import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPage } from "./page.js";

const vite = await loadPage();
document.addEventListener = () => {};
const { matchesIn, matchRects } = await vite.ssrLoadModule("/src/Find.tsx");

// Supply the visible nodes in document order, as the tree walker does.
globalThis.Node = {
  ELEMENT_NODE: 1,
  TEXT_NODE: 3,
  DOCUMENT_POSITION_FOLLOWING: 4,
};
globalThis.NodeFilter = {
  SHOW_ELEMENT: 1,
  SHOW_TEXT: 4,
  FILTER_ACCEPT: 1,
  FILTER_REJECT: 2,
  FILTER_SKIP: 3,
};

function installWalker(nodes) {
  document.createTreeWalker = (root, _mask, filter) => {
    const list = Array.isArray(root) ? root : nodes;
    let index = -1;
    return {
      set currentNode(node) {
        index = list.indexOf(node);
      },
      nextNode() {
        while (++index < list.length) {
          const node = list[index];
          if (
            !filter?.acceptNode ||
            filter.acceptNode(node) === NodeFilter.FILTER_ACCEPT
          )
            return node;
        }
        return null;
      },
    };
  };
}

installWalker([]);

function textNode(data, container, selectorKey, options = {}) {
  return {
    nodeType: Node.TEXT_NODE,
    data,
    length: data.length,
    isConnected: options.isConnected ?? true,
    parentElement: {
      closest: (selector) => {
        const parts = selector.split(/,\s*/);
        if (options.skipped && parts.includes(options.skipped)) return {};
        return parts.includes(selectorKey) ? container : null;
      },
      getClientRects: () => (options.hidden ? [] : [{}]),
    },
  };
}

function block(tag, ...pieces) {
  const container = {};
  return pieces.map((data) => textNode(data, container, tag));
}

function element(tag, options = {}) {
  return {
    nodeType: Node.ELEMENT_NODE,
    matches: (selector) => selector.split(/,\s*/).includes(tag),
    getClientRects: () => (options.hidden ? [] : [{}]),
  };
}

test("Find spans inline formatting within a block", () => {
  for (const tag of ["p", "li", "h2", "td", "pre"]) {
    const nodes = block(tag, "Now press ", "Enter", " to send.");
    assert.deepEqual(matchesIn(nodes, "Press Enter to"), [
      { start: [nodes[0], 4], end: [nodes[2], 3] },
    ]);
  }
  assert.deepEqual(matchesIn(block("p", "Now press ", "Enter"), ""), []);
});

test("Find does not rescan a code block for every highlighted token", () => {
  const nodes = block("pre", ...Array(128).fill(["id", ": "]).flat());
  let reads = 0;
  for (const node of nodes) {
    Object.defineProperty(node, "length", {
      get() {
        reads++;
        return node.data.length;
      },
    });
  }

  const matches = matchesIn(nodes, "id:");
  assert.equal(matches.length, 128);
  for (const [i, match] of matches.entries()) {
    assert.deepEqual(match.start, [nodes[2 * i], 0]);
    assert.deepEqual(match.end, [nodes[2 * i + 1], 1]);
  }
  // Count node visits instead of timing the search on a particular machine.
  assert.ok(reads <= 10 * nodes.length, `read node lengths ${reads} times`);
});

test("Find measures a shared parent once and checks it again on the next search", () => {
  const nodes = block("pre", "sum(", "n", ")");
  const code = nodes[0].parentElement;
  nodes[2].parentElement = code;
  let measurements = 0;
  code.getClientRects = () => (++measurements === 1 ? [{}] : []);

  assert.equal(matchesIn(nodes, "sum(n)").length, 1);
  assert.equal(measurements, 1);
  assert.equal(matchesIn(nodes, "sum(n)").length, 0);
});

test("Find keeps separate paragraphs, list items and table cells apart", () => {
  for (const tag of ["p", "li", "td"]) {
    const nodes = [...block(tag, "first"), ...block(tag, "second")];
    assert.deepEqual(matchesIn(nodes, "firstsecond"), []);
  }
});

test("Find keeps text separated by a line break or display formula apart", () => {
  const p = {};
  const broken = [
    textNode("First", p, "p"),
    element("br"),
    textNode("Second", p, "p"),
  ];
  assert.deepEqual(matchesIn(broken, "FirstSecond"), []);

  const math = {};
  const withDisplayMath = [
    textNode("Before ", p, "p"),
    element(".katex-display"),
    textNode("x", math, ".katex-display"),
    textNode("+", math, ".katex-display"),
    textNode("1", math, ".katex-display"),
    textNode(" After", p, "p"),
  ];
  assert.deepEqual(matchesIn(withDisplayMath, "Before x"), []);
  assert.deepEqual(matchesIn(withDisplayMath, "1 After"), []);
  assert.deepEqual(matchesIn(withDisplayMath, "x+1"), [
    { start: [withDisplayMath[2], 0], end: [withDisplayMath[4], 1] },
  ]);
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

test("Find measures only visible text nodes and skips disconnected matches", () => {
  const p = {};
  const first = textNode("See ", p, "p");
  const hidden = textNode("hidden", p, "p", { skipped: ".katex-mathml" });
  const link = textNode("Ollama", p, "p");
  const tail = textNode(" docs.", p, "p");
  const after = textNode(" later", p, "p");
  const nodes = [first, element("a"), hidden, link, tail, after];
  for (const [i, node] of nodes.entries()) {
    node.compareDocumentPosition = (other) =>
      nodes.indexOf(other) > i ? Node.DOCUMENT_POSITION_FOLLOWING : 0;
  }

  installWalker(nodes);
  const measured = [];
  document.createRange = () => {
    let startNode;
    let startOffset = 0;
    let endNode;
    let endOffset = 0;
    return {
      commonAncestorContainer: nodes,
      collapsed: false,
      setStart(node, offset) {
        startNode = node;
        startOffset = offset;
      },
      setEnd(node, offset) {
        endNode = node;
        endOffset = offset;
      },
      getClientRects() {
        measured.push([startNode.data.slice(startOffset, endOffset)]);
        return [{ left: startOffset, right: endOffset, width: 10, height: 16 }];
      },
    };
  };

  assert.equal(matchRects({ start: [first, 0], end: [tail, 5] }).length, 3);
  assert.deepEqual(measured, [["See "], ["Ollama"], [" docs"]]);

  // If the end node is detached or becomes hidden, stop safely without
  // measuring nodes past the match.
  const stale = textNode("gone", p, "p", { isConnected: false });
  assert.deepEqual(matchRects({ start: [first, 0], end: [stale, 4] }), []);
  assert.deepEqual(matchRects({ start: [stale, 0], end: [tail, 5] }), []);

  measured.length = 0;
  tail.parentElement.getClientRects = () => [];
  assert.equal(matchRects({ start: [first, 0], end: [tail, 5] }).length, 2);
  assert.deepEqual(measured, [["See "], ["Ollama"]]);

  installWalker([]);
});
