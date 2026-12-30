import type { Element, ElementContent, Root, RootContent } from "hast";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { visit } from "unist-util-visit";

type Direction = "ltr" | "rtl";

const LETTER = /\p{L}/u;
// Unicode blocks of right-to-left scripts: Hebrew, Arabic (with Persian, Urdu,
// Kurdish, Pashto, ...), Syriac, Thaana, N'Ko, Samaritan, Mandaic, their
// presentation forms, and the supplementary RTL ranges (Hanifi Rohingya,
// Yezidi, Adlam, ...). Ranges are used rather than \p{Script=...} names so
// that the regex works on every engine the app supports.
const RTL_LETTER =
  /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFC\u{10800}-\u{10FFF}\u{1E800}-\u{1EFFF}]/u;

// Share of words that must be RTL for a block to be laid out right-to-left.
// This is below half because RTL text often contains Latin product names,
// commands, and URLs. The browser's own dir="auto" only looks at the first
// letter, so it gets sentences like "Ollama هو برنامج" wrong.
const RTL_THRESHOLD = 0.4;

const TEXT_BLOCKS = new Set(["p", "h1", "h2", "h3", "h4", "h5", "h6"]);
const LISTS = new Set(["ul", "ol"]);

export function estimateDirection(text: string): Direction | undefined {
  let rtl = 0;
  let total = 0;
  for (const word of text.split(/\s+/)) {
    const letter = word.match(LETTER)?.[0];
    if (!letter) continue;
    total++;
    if (RTL_LETTER.test(letter)) rtl++;
  }
  if (total === 0) return undefined;
  return rtl / total > RTL_THRESHOLD ? "rtl" : "ltr";
}

const messageParser = unified().use(remarkParse);

// Sent and edited messages show the original text, including the backticks.
// Let Markdown match the delimiters, but keep the raw text outside the code.
export function messageDirection(text: string) {
  if (RTL_LETTER.test(text) && /`|~~~/.test(text)) {
    let prose = "";
    let from = 0;
    visit(messageParser.parse(text), ["code", "inlineCode"], (node) => {
      const { start, end } = node.position!;
      prose += text.slice(from, start.offset) + " ";
      from = end.offset!;
    });
    text = prose + text.slice(from);
  }
  return estimateDirection(text) ?? "auto";
}

function isMath(node: Element): boolean {
  const classes = node.properties.className;
  return (
    Array.isArray(classes) &&
    (classes.includes("katex") || classes.includes("katex-error"))
  );
}

// Code and math are always left-to-right and say nothing about the language
// of the text around them.
function isAlwaysLtr(node: Element): boolean {
  return node.tagName === "code" || node.tagName === "pre" || isMath(node);
}

function proseText(node: RootContent | ElementContent): string {
  if (node.type === "text") return node.value;
  if (node.type !== "element" || isAlwaysLtr(node)) return " ";
  // Markdown displays the description in place of the image.
  if (node.tagName === "img") return node.properties.alt ?? "";
  const text = node.children.map(proseText).join("");
  // Keep words in neighboring blocks (e.g. table cells) apart
  return TEXT_BLOCKS.has(node.tagName) || /^(li|td|th)$/.test(node.tagName)
    ? ` ${text} `
    : text;
}

function setDirection(
  node: RootContent | ElementContent,
  listDirection?: Direction,
  inherited?: Direction,
) {
  if (node.type !== "element") return;

  if (isAlwaysLtr(node)) {
    node.properties.dir = "ltr";
    return;
  }

  const { tagName } = node;
  let direction: Direction | undefined;
  if (LISTS.has(tagName)) {
    // Nested lists share a marker direction. Paragraphs and quotes inside
    // a list still follow their own words.
    listDirection ??= estimateDirection(proseText(node));
    direction = listDirection;
  } else if (
    TEXT_BLOCKS.has(tagName) ||
    tagName === "blockquote" ||
    tagName === "table" ||
    tagName === "td" ||
    tagName === "th"
  ) {
    direction = estimateDirection(proseText(node));
    // The column spacing uses the table's dir even when it only has numbers.
    if (tagName === "table") direction ??= inherited;
  }
  if (direction) node.properties.dir = direction;

  for (const child of node.children)
    setDirection(child, listDirection, direction ?? inherited);
  return direction;
}

/**
 * Sets `dir` on each block of rendered markdown based on its own text, so that
 * a response can mix languages (e.g. an English introduction followed by an
 * Arabic translation) and have each part laid out correctly.
 */
export default function rehypeTextDirection() {
  return (tree: Root) => {
    // A top-level numeric table follows the last block with a direction.
    let preceding: Direction | undefined;
    for (const child of tree.children)
      preceding = setDirection(child, undefined, preceding) ?? preceding;
  };
}
