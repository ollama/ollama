import type { Element, ElementContent, Root, RootContent } from "hast";
import { visit } from "unist-util-visit";
import { parseMarkup } from "./markup";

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
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : undefined;

  // In a translation request the quoted words can be in a different language.
  // Count them only if there's no prose outside the quotes.
  const outside = text.replace(/"[^"\n]*"|“[^“”\n]*”|«[^«»\n]*»/g, " ");
  if (LETTER.test(outside)) text = outside;

  let first: Direction | undefined;
  let rtl = 0;
  let total = 0;
  for (const word of text.split(/\s+/)) {
    const letter = word.match(LETTER)?.[0];
    if (!letter) continue;
    const right = RTL_LETTER.test(letter);
    first ??= right ? "rtl" : "ltr";
    total++;
    if (right) rtl++;
  }
  // With just one word in each script, follow the first, as in "Translate مرحبا".
  if (total <= 2) return first;
  return rtl / total > RTL_THRESHOLD ? "rtl" : "ltr";
}

// Sent and edited messages show the original text. Use the reply parser to
// leave code and formulas out of the word count without changing that text.
export function messageDirection(text: string) {
  if (RTL_LETTER.test(text) && /[`$]|~~~|\\[[(]/.test(text)) {
    let prose = "";
    let from = 0;
    const tree = parseMarkup(text, false);
    visit(tree, ["code", "inlineCode", "math", "inlineMath"], (node) => {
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

// A loose list wraps its labels in paragraphs. In a tight list the inline
// text sits directly in the item, before any quotation, table or sublist.
function itemLabel(item: ElementContent): string {
  if (item.type !== "element" || item.tagName !== "li") return "";
  let label = "";
  for (const child of item.children) {
    if (child.type === "element") {
      const tag = child.tagName;
      if (TEXT_BLOCKS.has(tag)) return proseText(child);
      if (tag === "blockquote" || tag === "table" || LISTS.has(tag)) break;
    }
    label += proseText(child);
  }
  return label;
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
    // Nested lists share the outer markers. Only look at the full contents
    // when the labels themselves have no words.
    listDirection ??=
      estimateDirection(node.children.map(itemLabel).join(" ")) ??
      estimateDirection(proseText(node));
    direction = listDirection;
  } else if (tagName === "table") {
    // Translated cells can outnumber the words in the header as rows arrive.
    // Keep the header's column order and let numeric tables follow the prose.
    const header = node.children.find(
      (child) => child.type === "element" && child.tagName === "thead",
    );
    direction =
      (header && estimateDirection(proseText(header))) ??
      estimateDirection(proseText(node)) ??
      inherited;
  } else if (
    TEXT_BLOCKS.has(tagName) ||
    tagName === "blockquote" ||
    tagName === "td" ||
    tagName === "th"
  ) {
    direction = estimateDirection(proseText(node));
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
