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

const TEXT_BLOCKS = new Set(["p", "h1", "h2", "h3", "h4", "h5", "h6"]);
const LISTS = new Set(["ul", "ol"]);

function countWords(text: string) {
  // A command like "لخص" can be followed by several URLs.
  text = text.replace(/\b(?:https?:\/\/|www\.)[^\s<>"“”«»]+/gi, " ");
  // Ignore translated words even before the closing quote arrives. Count
  // them when the whole message is a quotation. A trailing inch mark
  // after a number isn't an opening quote.
  const outside = text.replace(
    /"[^"\n]*"|(?<!\d)"[^"\n]*$|“[^”\n]*”?|«[^»\n]*»?/g,
    " ",
  );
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
  return { first, rtl, total };
}

// Keep numeric or evenly mixed text in the same Markdown piece as the
// preceding block. Each piece is rendered independently as a reply grows.
export function needsDirectionContext(line: string) {
  if (!RTL_LETTER.test(line)) return !LETTER.test(line);
  const { rtl, total } = countWords(line);
  return rtl * 2 === total;
}

export function estimateDirection(
  text: string,
  preceding?: Direction,
): Direction | undefined {
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : undefined;
  const { first, rtl, total } = countWords(text);
  // With just one word in each script, follow the first, as in "Translate مرحبا".
  if (total <= 2) return first;
  // A list of English words and their translations reaches an even split
  // after each pair. Keep its leading language. In prose the previous block
  // can break a tie when a sentence starts with a product name.
  if (rtl * 2 === total) return preceding ?? first;
  const threshold = first === "rtl" ? 0.4 : 0.5;
  return rtl / total > threshold ? "rtl" : "ltr";
}

// Drafts, sent and edited messages show the original text. Use the reply
// parser to leave code and formulas out of the word count.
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

function isNumeric(text: string) {
  return !LETTER.test(text) && /\p{N}/u.test(text);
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
      estimateDirection(proseText(node)) ??
      inherited;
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
  } else if (tagName === "td" || tagName === "th") {
    // A sign belongs to the left of its number even in a right-aligned cell.
    const text = proseText(node);
    const numeric = isNumeric(text);
    direction = numeric ? "ltr" : estimateDirection(text);
    const { align } = node.properties;
    if (inherited === "rtl") {
      // Treat :--- as the start of the column. Keep ordinary labels free
      // to wrap, since the stylesheet reserves "right" for unbroken values.
      if (align === "left")
        node.properties.align = direction === "ltr" ? "end" : "start";
      else if (numeric && !align) node.properties.align = "right";
    }
  } else if (TEXT_BLOCKS.has(tagName) || tagName === "blockquote") {
    const text = proseText(node);
    direction = estimateDirection(text, inherited);
    if (!direction && /\p{N}/u.test(text)) direction = inherited;
  }
  if (direction) node.properties.dir = direction;

  const context = direction ?? inherited;
  for (const [i, child] of node.children.entries()) {
    // Keep signs and groups of digits together without moving the markers.
    if (
      context === "rtl" &&
      (tagName === "li" || TEXT_BLOCKS.has(tagName)) &&
      child.type === "text" &&
      isNumeric(child.value)
    ) {
      node.children[i] = {
        type: "element",
        tagName: "bdi",
        properties: { dir: "ltr" },
        children: [child],
      };
    } else {
      setDirection(child, listDirection, context);
    }
  }
  return direction;
}

/**
 * Sets `dir` on each block of rendered markdown based on its own text, so that
 * a response can mix languages (e.g. an English introduction followed by an
 * Arabic translation) and have each part laid out correctly.
 */
export default function rehypeTextDirection() {
  return (tree: Root) => {
    // A block of numbers follows the last block with a direction.
    let preceding: Direction | undefined;
    for (const child of tree.children)
      preceding = setDirection(child, undefined, preceding) ?? preceding;
  };
}
