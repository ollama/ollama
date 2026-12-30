import { parse, postprocess, preprocess } from "micromark";
import { gfm } from "micromark-extension-gfm";
import { math } from "./math";

const extensions = [gfm()];
const literal = new Set([
  "codeText",
  "codeFenced",
  "codeIndented",
  "resource",
  "definition",
  "reference",
  "autolink",
  "literalAutolink",
]);

// Use the same Markdown tokenizer as react-markdown. Only prose can contain
// formulas. While a reply streams in, keep code, addresses and whole formulas
// out of the way of tidy, even in a list or quote or an unfinished fence.
export function markup(text: string, live: boolean): string {
  if (!live && !/[$\\]/.test(text)) return text;
  // A long code block can arrive a few characters per frame. If the piece
  // starts with a fence and there's no possible closer, it's all code.
  const fence = /^ {0,3}(`{3,}|~{3,})[\w.+-]*\r?\n/.exec(text);
  if (fence && !text.includes(fence[1], fence[0].length)) return text;

  const kept: string[] = [];
  const keep = (s: string) => {
    kept.push(s);
    return `\uE000${kept.length - 1}\uE001`;
  };
  const restore = (s: string) =>
    s.replace(/\uE000(\d+)\uE001/g, (_, n: string) => kept[Number(n)]);
  // Escape the marker itself when it occurs in the reply.
  const plain = (s: string) => s.replace(/\uE000/g, keep);
  let pending = "";
  const prose = (s: string, last: boolean) => {
    const rendered = math(pending + plain(s), live && last);
    pending = "";
    // A formula can contain a saved link destination. Restore it before
    // setting the whole formula aside for streaming cleanup.
    return live
      ? rendered.replace(/\$\$[\s\S]*?\$\$/g, (tex) => keep(restore(tex)))
      : rendered;
  };
  let out = "";
  let from = 0;
  let afterCode = 0;
  // A single trailing newline doesn't end a paragraph.
  let inlineStart = text.lastIndexOf("\n", text.length - 2) + 1;
  // Skip the extra parse for plain text.
  if (/[`<\]\t@]|~~~| {4}|https?:\/\/|www\./i.test(text)) {
    const chunks = preprocess()(text, undefined, true);
    const events = postprocess(parse({ extensions }).document().write(chunks));
    for (const [kind, token] of events) {
      if (kind !== "enter") continue;
      // An inline code span can cross lines within a paragraph.
      if (token.type === "paragraph" && token.end.offset >= inlineStart) {
        inlineStart = token.start.offset;
      }
      if (!literal.has(token.type)) continue;
      const start = token.start.offset;
      if (start < from) continue;
      const before = text.slice(from, start);
      from = token.end.offset;
      const value = text.slice(start, from);
      // Markdown reads [f](x) in $T[f](x)$ as a link. Hide its destination
      // without separating the opening and closing formula delimiters.
      if (token.type === "resource" || token.type === "reference") {
        pending += plain(before) + keep(value);
        continue;
      }
      out += prose(before, false) + keep(value);
      if (token.type === "codeFenced" || token.type === "codeIndented") {
        afterCode = out.length;
      }
    }
  }
  // The parser only recognizes a code span once both ends have arrived.
  // While streaming, supply any missing closing backticks.
  const tail = Math.max(from, inlineStart);
  const open = live && /(?<![\\`])`+/.exec(text.slice(tail));
  if (open) {
    const start = tail + open.index;
    out += prose(text.slice(from, start), false);
    const code = text.slice(start + open[0].length).replace(/`+$/, "");
    if (code) out += keep(open[0] + code + open[0]);
  } else {
    out += prose(text.slice(from), true);
  }
  if (live) out = out.slice(0, afterCode) + tidy(out.slice(afterCode));
  return restore(out);
}

// begun says a reply streaming in has something to show yet.
export function begun(text = ""): boolean {
  const first = text.trimStart();
  return first !== "`" && first !== "``" && !!tidy(first).trim();
}

// Only the last paragraph can be unfinished. Close bold and struck spans,
// show a link's text while its address arrives, and wait for the rest of
// a list item, heading or table before showing its marker.
function tidy(text: string): string {
  const gap = text.lastIndexOf("\n\n");
  const cut = gap < 0 ? 0 : gap + 2;
  const head = text.slice(0, cut);
  let tail = text.slice(cut);

  // A table's top waits until the line under it says it's a table.
  if (/^ {0,3}\|/.test(tail) && !/^ {0,3}\|? *:?-+:? *\|/m.test(tail)) {
    return head.trimEnd();
  }
  tail = unlinked(tail);
  // A last line that's only a mark, or one and the start of its box or of
  // bold text.
  tail = tail.replace(
    /(^|\n)[ \t]*([-*+]|\d+[.)]|#{1,6}|>)([ \t]+(\[[ xX]\][ \t]*)?[*_~`]*)?$/,
    "$1",
  );
  for (const mark of ["**", "~~"]) {
    if (tail.split(mark).length % 2 === 0) {
      tail = tail.trimEnd();
      tail = tail.endsWith(mark) ? tail.slice(0, -mark.length) : tail + mark;
    }
  }
  return head + tail;
}

// unlinked has a link or image that isn't finished as only its text.
function unlinked(text: string): string {
  const bare = (at: number, end: number) =>
    text.slice(0, text[at - 1] === "!" ? at - 1 : at) + text.slice(at + 1, end);
  const line = text.lastIndexOf("\n") + 1;
  // The first with an address that's still open.
  let to = text.indexOf("](", Math.max(line, text.lastIndexOf(")") + 1));
  for (; to >= 0; to = text.indexOf("](", to + 2)) {
    const from = Math.max(line, to && text.lastIndexOf("]", to - 1) + 1);
    const at = text.slice(from, to).indexOf("[");
    if (at < 0) continue;
    text = bare(from + at, to);
    break;
  }
  // A bracket before a closing parenthesis may be an interval like [0, 1).
  const at = text.indexOf(
    "[",
    Math.max(line, text.lastIndexOf("]") + 1, text.lastIndexOf(")") + 1),
  );
  return at < 0 ? text : bare(at, text.length);
}
