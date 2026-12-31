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
const BLOCK = /^(p|h\d|ul|ol|blockquote|table|pre)$/;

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
  let capitalized = false;
  let sentence = false;
  for (const word of text.split(/\s+/)) {
    const letter = word.match(LETTER)?.[0];
    if (!letter) continue;
    const right = RTL_LETTER.test(letter);
    // "The Arabic phrase" and "Open the Settings app" start like sentences.
    // "Visual Studio Code" and "Apple macOS" can still introduce RTL prose.
    if (!first) {
      first = right ? "rtl" : "ltr";
      capitalized = /^\p{Lu}\p{Ll}+$/u.test(word);
    } else if (
      capitalized &&
      !rtl &&
      !right &&
      /^(?:\p{Ll}+|\p{L}+,)$/u.test(word)
    ) {
      sentence = true;
    }
    total++;
    if (right) rtl++;
  }
  return { first, rtl, total, sentence };
}

// The browser's own dir="auto" only looks at the first letter, so it gets
// sentences like "Ollama هو برنامج" wrong. Count the words instead. RTL text
// often has Latin names in it, so a quarter of the words is enough where the
// context is RTL, or without one, where the text starts in RTL.
export function estimateDirection(
  text: string,
  context?: Direction,
  emphasized = false,
): Direction | undefined {
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : undefined;
  const { first, rtl, total, sentence } = countWords(text);
  if (!total) return;
  // An English article followed by a lowercase word introduces prose even
  // without markup. A name like "The Beatles" can still start RTL text.
  if (/^\s*(?:[Tt]he|[Aa]n?)\s+\p{Ll}+\s/u.test(text)) return "ltr";
  // A phrase being explained can be longer than the explanation. Two
  // unmarked words alone could also be a command like "Ollama run".
  if (sentence && (total - rtl > 2 || emphasized || /\*\*|__/.test(text)))
    return "ltr";
  if ((context ?? first) === "rtl") return rtl * 4 >= total ? "rtl" : "ltr";
  if (rtl * 2 === total) return first;
  return rtl * 2 > total ? "rtl" : "ltr";
}

// Keep short names with RTL prose, but let instructions like "Click Save."
// go their own way.
function isName(text: string) {
  if (RTL_LETTER.test(text) || /[.!?…]\s*$/u.test(text)) return false;
  const { total, sentence } = countWords(text);
  return total <= 4 && !sentence;
}

// A list goes the way most of its items start. Counting all the words would
// move a list of translations each time one was longer than what it translates.
// In RTL text, an item can start with a Latin name, or be one.
function listDirection(labels: string[], context?: Direction) {
  const all = labels.join(" ");
  if (context !== "rtl" && !RTL_LETTER.test(all)) return estimateDirection(all);
  let first: Direction | undefined;
  let balance = 0;
  for (const label of labels) {
    const words = countWords(label);
    if (!words.first) continue;
    const right =
      words.first === "rtl" ||
      (context === "rtl" && (words.rtl > 0 || isName(label)));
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

// What a block says itself, before any other block in it.
function inline(node: Element): ElementContent[] {
  const end = node.children.findIndex(
    (child) => child.type === "element" && BLOCK.test(child.tagName),
  );
  return end < 0 ? node.children : node.children.slice(0, end);
}

// A loose list wraps its labels in paragraphs. In a tight list the inline
// text sits directly in the item.
function itemLabel(item: ElementContent): string {
  if (item.type !== "element" || item.tagName !== "li") return "";
  const label = inline(item);
  const next = item.children[label.length];
  return next?.type === "element" && TEXT_BLOCKS.has(next.tagName)
    ? proseText(next)
    : label.map(proseText).join("");
}

function isNumeric(text: string) {
  return !LETTER.test(text) && /\p{N}/u.test(text);
}

const ltr = (children: ElementContent[]): Element => ({
  type: "element",
  tagName: "bdi",
  properties: { dir: "ltr" },
  children,
});

// A number with its sign and unit, or a sum. Numbers in a series, "1, 2, 3",
// are each on their own.
const NUMBER =
  /([-+−±]?\p{Sc}?\p{N}(?:(?:[^\n,،;؛]|,(?=\p{N}))*[\p{N}%٪‰°\p{Sc}])?)/u;

// A number after RTL text keeps its sign in front, but not the punctuation
// before it: the colon of "**السعر**: 500" belongs next to the label. One after
// a Latin name, as in "**Python** 3.12", already goes with the name.
function isolateNumbers(
  child: ElementContent,
  at: number,
  all: ElementContent[],
): ElementContent[] {
  if (child.type !== "text" || !isNumeric(child.value)) return [child];
  const before = all.slice(0, at).map(proseText).join("").match(/\p{L}/gu);
  if (before && !RTL_LETTER.test(before.at(-1)!)) return [child];
  return child.value
    .split(NUMBER)
    .map((value, i) =>
      i % 2 ? ltr([{ type: "text", value }]) : { type: "text", value },
    );
}

// Text without RTL letters, such as "C++" or "12 × 5 = 60", keeps its own order
// on the right side of RTL text.
function keepOrder(node: Element) {
  const label = inline(node);
  const text = label.map(proseText).join("");
  if (RTL_LETTER.test(text)) {
    node.children = node.children.flatMap(isolateNumbers);
  } else if (/[\p{L}\p{N}]/u.test(text)) {
    // A checkbox stays next to the edge.
    const box = label[0].type === "element" && label[0].tagName === "input";
    const words = label.slice(box ? 1 : 0);
    node.children.splice(box ? 1 : 0, words.length, ltr(words));
  }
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
  if (tagName === "ul" || tagName === "ol") {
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
    // A sign belongs to the left of its number.
    const text = proseText(node);
    direction = isNumeric(text) ? "ltr" : estimateDirection(text, inherited);
    // :--- is the start of a column, which is on the right in an RTL table.
    if (node.properties.align === "left") delete node.properties.align;
  } else if (TEXT_BLOCKS.has(tagName) || tagName === "blockquote") {
    const text = proseText(node);
    const name =
      inherited === "rtl" && tagName !== "blockquote" && isName(text);
    const emphasized = node.children.some(
      (child) =>
        child.type === "element" &&
        (child.tagName === "strong" || child.tagName === "em"),
    );
    direction = name
      ? "rtl"
      : (estimateDirection(text, inherited, emphasized) ?? inherited);
  }
  if (direction) node.properties.dir = direction;

  inherited = direction ?? inherited;
  if (inherited === "rtl" && (tagName === "li" || TEXT_BLOCKS.has(tagName)))
    keepOrder(node);
  for (const child of node.children) setDirection(child, outerList, inherited);
  return direction;
}

// The language a reply is in, and that of the last text in it.
export type Language = { reply?: Direction; last?: Direction };

/**
 * Sets `dir` on each block of rendered markdown based on its own text, so that
 * a response can mix languages (e.g. an English introduction followed by an
 * Arabic translation) and have each part laid out correctly. A long reply is
 * drawn in pieces: each goes on from the last one, and says where it ended.
 */
export default function rehypeTextDirection(
  { reply, last }: Language = {},
  ended?: (language: Language) => void,
) {
  return (tree: Root) => {
    const blocks = tree.children.filter((child) => child.type === "element");
    for (const [i, block] of blocks.entries()) {
      const text = proseText(block);
      const prose = TEXT_BLOCKS.has(block.tagName);
      // Numbers go with the text before them, and so do names in an RTL reply.
      const own =
        RTL_LETTER.test(text) || (reply === "ltr" && LETTER.test(text));
      let context = own ? reply : last;
      if (context === "rtl" && prose && isName(text)) {
        // The title of a text in English goes with the sentence under it.
        const next = blocks[i + 1];
        const under = next?.tagName === "p" ? proseText(next) : "";
        if (!RTL_LETTER.test(under) && !isName(under)) context = "ltr";
      }
      const direction = setDirection(block, undefined, context);
      reply ??= direction;
      // A list or a quotation can be in another language than the text.
      if (prose || !last) last = direction ?? last;
    }
    ended?.({ reply, last });
  };
}
