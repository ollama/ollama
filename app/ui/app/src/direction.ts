import type { Element, ElementContent, Root } from "hast";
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

// Count words in mixed prose so "Ollama هو برنامج" can start with a Latin
// name. Ignore links and quoted translations when there's other text.
export function estimateDirection(
  text: string,
  context?: Direction,
  live = false,
): Direction | undefined {
  if (!RTL_LETTER.test(text)) return LETTER.test(text) ? "ltr" : undefined;
  text = text.replace(URLS, " ");
  const outside = text.replace(QUOTED, " ");
  if (LETTER.test(outside)) text = outside;

  const opening = text.split(RTL_LETTER, 1)[0].trim();
  const first = LETTER.test(opening) ? "ltr" : "rtl";
  // A label like "Translate:" introduces the text that follows.
  if (first === "ltr" && /[:–—](?:\s|$)|,\P{L}*$/u.test(opening)) return first;

  let ltr = 0;
  let rtl = 0;
  for (const word of text.split(/\s+/)) {
    const letter = word.match(LETTER)?.[0];
    if (!letter) continue;
    if (RTL_LETTER.test(letter)) rtl++;
    else ltr++;
  }
  if (!rtl) return ltr ? "ltr" : undefined;
  // A phrase like "What does … mean?" can start with just two words
  // while streaming. A title like "Visual Studio Code" needn't be prose.
  if (
    (live || ltr > 2 || /^(?:the|an?)\s/i.test(opening)) &&
    /\p{L}\s+\p{Ll}+(?:\s|$)/u.test(opening)
  )
    return "ltr";

  // In RTL prose, one word in four suffices to allow for embedded names.
  if ((context ?? first) === "rtl") return rtl * 3 >= ltr ? "rtl" : "ltr";
  if (rtl === ltr) return first;
  return rtl > ltr ? "rtl" : "ltr";
}

// Ignore inline code and math. Keep pasted blocks so each line of code
// can choose its own direction in the text box.
function withoutInlineCode(text: string) {
  if (!/[`$]|\\[[(]/.test(text)) return text;
  let tree;
  try {
    tree = parseMarkup(text, false);
  } catch {
    return text;
  }
  let prose = "";
  let from = 0;
  visit(tree, ["inlineCode", "inlineMath"], (node) => {
    const { start, end } = node.position!;
    if (start.line !== end.line) return;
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
  const prose = withoutInlineCode(text).replace(URLS, " ");
  for (const line of prose.split("\n")) {
    const own = estimateDirection(line);
    if (own && direction && own !== direction) return "auto";
    direction ??= own;
  }
  return direction ?? "auto";
}

// Code and math are left-to-right and don't contribute words to prose.
function isAlwaysLtr(node: Element): boolean {
  if (node.tagName === "code" || node.tagName === "pre") return true;
  const classes = node.properties.className;
  return (
    Array.isArray(classes) &&
    (classes.includes("katex") || classes.includes("katex-error"))
  );
}

function proseText(node: ElementContent): string {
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

// A blank line between items wraps each label in its own paragraph.
// It still belongs with the marker, unlike any paragraphs that follow.
function labelBlock(item: Element) {
  const first = item.children.find(
    (child) => child.type !== "text" || child.value.trim(),
  );
  if (first?.type === "element" && TEXT_BLOCKS.has(first.tagName)) return first;
}

// The first letter or command in a label sets the side of all the markers.
function listDirection(list: Element): Direction | undefined {
  for (const item of list.children) {
    if (item.type !== "element" || item.tagName !== "li") continue;
    for (const child of labelBlock(item)?.children ?? inline(item)) {
      if (child.type === "element" && isAlwaysLtr(child)) return "ltr";
      const letter = proseText(child).match(LETTER)?.[0];
      if (letter) return RTL_LETTER.test(letter) ? "rtl" : "ltr";
    }
  }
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
function isolateNumbers(children: ElementContent[]): ElementContent[] {
  let afterLtr = false;
  return children.flatMap((child) => {
    const last = proseText(child).match(/(\p{L})\P{L}*$/u)?.[1];
    if (last) afterLtr = !RTL_LETTER.test(last);
    if (afterLtr || child.type !== "text" || !isNumeric(child.value))
      return [child];
    return child.value
      .split(NUMBER)
      .map((value, i) =>
        i % 2 ? ltr([{ type: "text", value }]) : { type: "text", value },
      );
  });
}

// Text without RTL letters, such as "C++" or "12 × 5 = 60", keeps its own order
// on the right side of RTL text.
function keepOrder(node: Element) {
  const label = inline(node);
  const text = label.map(proseText).join("");
  if (RTL_LETTER.test(text)) {
    node.children = isolateNumbers(node.children);
  } else if (/[\p{L}\p{N}]/u.test(text)) {
    // A checkbox stays next to the edge.
    const box = label[0].type === "element" && label[0].tagName === "input";
    const words = label.slice(box ? 1 : 0);
    node.children.splice(box ? 1 : 0, words.length, ltr(words));
  }
}

function setDirection(
  node: ElementContent,
  inherited?: Direction,
  outerList?: Direction,
  direction?: Direction,
) {
  if (node.type !== "element") return;

  if (isAlwaysLtr(node)) {
    node.properties.dir = "ltr";
    return;
  }

  const { tagName } = node;
  if (tagName === "ul" || tagName === "ol") {
    // Nested lists share the outer markers. Use the full contents only
    // when the labels themselves have no words.
    outerList ??=
      listDirection(node) ?? estimateDirection(proseText(node)) ?? inherited;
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
    direction ??= estimateDirection(proseText(node), inherited) ?? inherited;
  }
  if (direction) node.properties.dir = direction;

  inherited = direction ?? inherited;
  if (inherited === "rtl" && (tagName === "li" || TEXT_BLOCKS.has(tagName)))
    keepOrder(node);
  const label = tagName === "li" ? labelBlock(node) : undefined;
  for (const child of node.children) {
    const fixed = child === label ? outerList : undefined;
    setDirection(child, inherited, outerList, fixed);
  }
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
  live?: string,
) {
  return (tree: Root) => {
    for (const block of tree.children) {
      if (block.type !== "element") continue;
      const prose = TEXT_BLOCKS.has(block.tagName);
      // Use the reply's language for mixed prose. Numbers follow the last
      // paragraph, and a new heading or paragraph can stand on its own.
      const text = proseText(block);
      const context = LETTER.test(text) ? reply : last;
      const pending = !!live && block === tree.children.at(-1);
      // A number may introduce an English heading, list or paragraph.
      // Wait only on the first line, never hide an earlier list item.
      if (
        pending &&
        last === "rtl" &&
        /^\d{1,9}[.)]?$/.test(text.trim()) &&
        !/[\p{L}\r\n]/u.test(live.slice(block.position?.start.offset))
      ) {
        tree.children.pop();
        break;
      }
      const own = prose ? estimateDirection(text, context, pending) : undefined;
      const direction = setDirection(block, context, undefined, own);
      reply ??= direction;
      // A list or a quotation can be in another language than the text.
      if (prose || !last) last = direction ?? last;
    }
    ended?.({ reply, last });
  };
}
