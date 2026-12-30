import type { Element, ElementContent, Root, RootContent } from "hast";
import { visit } from "unist-util-visit";
import { parseMarkup } from "./markup";

export type Direction = "ltr" | "rtl";

const LETTER = /\p{L}/u;
const URLS = /\b(?:https?:\/\/|www\.)[^\s<>"“”«»]+/gi;
// Unicode blocks of right-to-left scripts: Hebrew, Arabic (with Persian, Urdu,
// Kurdish, Pashto, ...), Syriac, Thaana, N'Ko, Samaritan, Mandaic, their
// presentation forms, and the supplementary RTL ranges (Hanifi Rohingya,
// Yezidi, Adlam, ...). Ranges are used rather than \p{Script=...} names so
// that the regex works on every engine the app supports.
const RTL_LETTER =
  /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFC\u{10800}-\u{10FFF}\u{1E800}-\u{1EFFF}]/u;

const TEXT_BLOCKS = new Set(["p", "h1", "h2", "h3", "h4", "h5", "h6"]);
const LISTS = new Set(["ul", "ol"]);

// Words quoted in a sentence can be in another language than it. Their closing
// quote may not have arrived yet. A mark after a letter or a number isn't an
// opening one: it's an inch, or part of a Hebrew abbreviation. One before a
// letter isn't a closing one: it's an apostrophe.
const QUOTED =
  /"[^"\n]*"|(?<![\p{L}\d])"[^"\n]*$|“[^”\n]*”?|«[^»\n]*»?|(?<![\p{L}\d])'(?:[^'\n]|'(?=\p{L}))*(?:'|$)|‘(?:[^’\n]|’(?=\p{L}))*’?/gu;

function countWords(text: string) {
  // A command like "لخص" can be followed by several URLs.
  text = text.replace(URLS, " ");
  // Count quoted words only if there's nothing else.
  const outside = text.replace(QUOTED, " ");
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

// The browser's own dir="auto" only looks at the first letter, so it gets
// sentences like "Ollama هو برنامج" wrong. Count the words instead. RTL text
// often has Latin names in it, so once it has started, or follows other RTL
// text, a quarter of the words is enough. That also keeps a sentence such as
// "ثبّت Docker Desktop ثم" from moving as it streams in.
export function estimateDirection(
  text: string,
  preceding?: Direction,
): Direction | undefined {
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : undefined;
  const { first, rtl, total } = countWords(text);
  if (!total) return;
  const started = first === "rtl" || preceding === "rtl";
  return (started ? rtl * 4 >= total : rtl * 2 > total) ? "rtl" : "ltr";
}

// A list goes the way most of its items start. Counting all the words would
// move a list of translations each time one was longer than what it translates.
// In RTL text, an item can start with a Latin name.
function listDirection(labels: string[], preceding?: Direction) {
  let first: Direction | undefined;
  let balance = 0;
  for (const label of labels) {
    const words = countWords(label);
    if (!words.first) continue;
    const right = words.first === "rtl" || (preceding === "rtl" && words.rtl);
    first ??= right ? "rtl" : "ltr";
    balance += right ? 1 : -1;
  }
  return balance ? (balance > 0 ? "rtl" : "ltr") : first;
}

// Use the reply parser to leave out code and formulas, which say nothing about
// the language of the text around them. Text made to break the parser, which
// has no Guard here, is left as it is.
function withoutCode(text: string) {
  if (!/[`$]|~~~|\\[[(]/.test(text)) return text;
  let tree;
  try {
    tree = parseMarkup(text, false);
  } catch {
    return text;
  }
  let prose = "";
  let from = 0;
  visit(tree, ["code", "inlineCode", "math", "inlineMath"], (node) => {
    const { start, end } = node.position!;
    prose += text.slice(from, start.offset) + " ";
    from = end.offset!;
  });
  return prose + text.slice(from);
}

// Drafts, sent and edited messages show the original text. Where its lines go
// different ways, as in a request to translate the text under it, "auto" lets
// each go its own.
export function messageDirection(text: string): Direction | "auto" {
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : "auto";
  let direction: Direction | undefined;
  const prose = withoutCode(text).replace(URLS, " ");
  for (const line of prose.split("\n")) {
    const own = estimateDirection(line);
    if (own && direction && own !== direction) return "auto";
    direction ??= own;
  }
  return direction ?? "auto";
}

export const hasRtl = (text: string) => RTL_LETTER.test(text);

// The direction of the last text in a finished piece of a reply.
export function lastDirection(text: string) {
  const blocks = withoutCode(text).split(/\n\s*\n/);
  for (const block of blocks.reverse()) {
    const direction = estimateDirection(block);
    if (direction) return direction;
  }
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

// A number with its sign and unit, or a sum. Numbers in a series, "1, 2, 3",
// are each on their own.
const NUMBER =
  /[-+−±]?\p{Sc}?\p{N}(?:(?:[^\n,،;؛]|,(?=\p{N}))*[\p{N}%٪‰°\p{Sc}])?/gu;

// Keep signs and groups of digits together, but not with the punctuation
// around them: the colon of "**السعر**: 500" belongs next to the label.
function isolateNumbers(child: ElementContent): ElementContent[] {
  if (child.type !== "text" || !isNumeric(child.value)) return [child];
  const out: ElementContent[] = [];
  let from = 0;
  const text = (to: number) => {
    if (to > from)
      out.push({ type: "text", value: child.value.slice(from, to) });
  };
  for (const { 0: value, index } of child.value.matchAll(NUMBER)) {
    text(index);
    out.push({
      type: "element",
      tagName: "bdi",
      properties: { dir: "ltr" },
      children: [{ type: "text", value }],
    });
    from = index + value.length;
  }
  text(child.value.length);
  return out;
}

function setDirection(
  node: RootContent | ElementContent,
  outerList?: Direction,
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
    outerList ??=
      listDirection(node.children.map(itemLabel), inherited) ??
      estimateDirection(proseText(node)) ??
      inherited;
    direction = outerList;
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
    direction = estimateDirection(proseText(node), inherited) ?? inherited;
  }
  if (direction) node.properties.dir = direction;

  const context = direction ?? inherited;
  if (context === "rtl" && (tagName === "li" || TEXT_BLOCKS.has(tagName)))
    node.children = node.children.flatMap(isolateNumbers);
  for (const child of node.children) setDirection(child, outerList, context);
  return direction;
}

/**
 * Sets `dir` on each block of rendered markdown based on its own text, so that
 * a response can mix languages (e.g. an English introduction followed by an
 * Arabic translation) and have each part laid out correctly. A block of numbers
 * follows the text before it, which can be in the preceding piece of a reply.
 */
export default function rehypeTextDirection(preceding?: Direction) {
  return (tree: Root) => {
    for (const child of tree.children)
      preceding = setDirection(child, undefined, preceding) ?? preceding;
  };
}
