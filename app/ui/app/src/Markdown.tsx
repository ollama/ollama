import { memo, useEffect, useRef, useState, type ReactNode } from "react";
import ReactMarkdown, {
  type Components,
  type ExtraProps,
  type Options,
} from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import { Guard } from "./Guard";
import { Highlight } from "./Highlight";
import { apart, math } from "./math";
import { CopyButton } from "./ui";

// These stay the same from one drawing to the next, so a reply streaming in
// keeps the links and code it has rather than making them again. A formula
// that can't be drawn shows as it was written.
const plugins: Options["remarkPlugins"] = [
  remarkGfm,
  [remarkMath, { singleDollarTextMath: false }],
];
const formulas: Options["rehypePlugins"] = [
  [rehypeKatex, { errorColor: "inherit", strict: false, maxSize: 40 }],
];
// block is a part of a reply that goes the way its words do: from the right in
// Arabic or Hebrew.
const block =
  (Tag: "p" | "ul" | "ol" | "blockquote" | "h1" | "h2" | "h3" | "h4") =>
  ({ node: _, ...props }: { node?: unknown; children?: ReactNode }) => (
    <Tag dir="auto" {...props} />
  );
const components: Components = {
  p: block("p"),
  ul: block("ul"),
  ol: block("ol"),
  blockquote: block("blockquote"),
  h1: block("h1"),
  h2: block("h2"),
  h3: block("h3"),
  h4: block("h4"),
  // A link says where it goes, which its words may not. One that isn't to a
  // website, or whose address was taken out, such as a javascript: one, is only
  // its words.
  a: ({ href, children }) =>
    /^(https?|mailto):/i.test(href ?? "") ? (
      <a href={href} title={href} target="_blank" rel="noreferrer">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
  img: ({ alt }) => (alt ? <span>{alt}</span> : null),
  pre: ({ children }) => <Code>{children}</Code>,
  // A table too wide for the chat scrolls by itself.
  table: ({ node, children }) => (
    <div className="table">
      <table className={columns(node) > 5 ? "many" : undefined}>
        {children}
      </table>
    </div>
  ),
  code: ({ className, children }) => {
    const language = className?.match(/language-(\S+)/)?.[1];
    return (
      <code>
        {language ? (
          <Highlight code={String(children ?? "")} language={language} />
        ) : (
          children
        )}
      </code>
    );
  },
};

// columns is how many columns a table has.
type Element = ExtraProps["node"];
function columns(table: Element): number {
  const first = (e: Element) =>
    e?.children.find((c) => c.type === "element") as Element;
  const row = first(first(table));
  return row?.children.filter((c) => c.type === "element").length ?? 0;
}

// Code is a block of code, with a button that copies it.
function Code({ children }: { children?: ReactNode }) {
  const pre = useRef<HTMLPreElement>(null);
  return (
    <div className="code group/code">
      <pre ref={pre}>{children}</pre>
      <CopyButton
        label="Copy code"
        text={() => pre.current?.textContent?.trimEnd() ?? ""}
        className="absolute top-1.5 right-1.5 bg-page opacity-0 group-hover/code:opacity-100 focus-visible:opacity-100"
      />
    </div>
  );
}

// Markdown draws a reply, styled by .md in index.css. react-markdown builds
// React elements rather than HTML, so a reply can't put markup in the page.
// Links open in the browser. An image shows as its description: loading it
// would tell its site whatever the model put in the address.
//
// A reply streaming in (live) shows at a steady pace however its words
// arrive, drawn up to a hard edge with nothing fading, and its markdown
// never shows half written: see useSteady and tidy. A reply cut off as
// it wrote, when the person sent another message, ends as cleanly.
export const Markdown = memo(function Markdown({
  text,
  live = false,
}: {
  text: string;
  live?: boolean;
}) {
  // gpt-oss numbers the pages it cites, as 【1†L2-L4】, which says nothing here.
  text = text.replace(/ ?【\d+†[^】]*(】|$)/g, "");
  const [shown, moving] = useSteady(text, live);
  return (
    <div className="md">
      <Guard
        instead={
          <p dir="auto" className="whitespace-pre-wrap">
            {text}
          </p>
        }
      >
        {pieces(moving ? shown : text).map((piece, i, all) => (
          <Piece key={i} text={piece} live={moving && i === all.length - 1} />
        ))}
      </Guard>
    </div>
  );
});

// Piece is a part of a reply, drawn again only as it changes.
const Piece = memo(function Piece({
  text,
  live,
}: {
  text: string;
  live: boolean;
}) {
  return (
    <ReactMarkdown
      remarkPlugins={plugins}
      rehypePlugins={formulas}
      components={components}
    >
      {apart(math(text, live), (t) => tidy(t, !live))}
    </ReactMarkdown>
  );
});

// pieces are a reply's parts, of enough characters or more: each starts with
// a block that has nothing to do with what's before it. So while a long reply
// streams in, only its end is drawn again. Where it's split depends only on
// what's before, so it stays as more comes. One with a link's address set
// apart, which can be used anywhere in it, is all one, and so is one with HTML
// that can have empty lines in it.
const enough = 1000;
const whole = /^ {0,3}\[[^\]]+\]:|<(?:!--|pre|script|style|textarea)/i;
export function pieces(text: string): string[] {
  const out: string[] = [];
  let from = 0;
  let fence = "";
  let formula = false;
  let empty = false;
  for (let at = 0, end; (end = text.indexOf("\n", at)) >= 0; at = end + 1) {
    const line = text.slice(at, end);
    // One in a list may go on with it.
    const starts = empty && /^(?![-*+](\s|$)|\d+[.)])\S/.test(line);
    if (starts && !fence && !formula && at - from >= enough) {
      out.push(text.slice(from, at));
      from = at;
    }
    empty = !line.trim();
    const mark = /^ {0,3}(`{3,}|~{3,})/.exec(line)?.[1] ?? "";
    if (fence) {
      if (mark.startsWith(fence) && line.trim() === mark) fence = "";
    } else if (mark) {
      fence = mark;
    } else if (whole.test(line)) {
      return [text];
    } else if (/\$\$|\\[[\]]/.test(line)) {
      for (const [m] of line.replace(/`[^`]*`/g, "").matchAll(/\$\$|\\[[\]]/g))
        formula = m === "$$" ? !formula : m === "\\[";
    }
  }
  return [...out, text.slice(from)];
}

// useSteady is how much of a reply to show, and whether it's still
// moving. While the reply streams in, what's shown catches up with what's
// come a few characters each frame, taking about a sixth of a second
// however much is waiting: bursts of words flow in rather than jump. A
// reply that's already there shows at once.
function useSteady(text: string, live: boolean): [string, boolean] {
  const [shown, setShown] = useState(text.length);
  const latest = useRef(text);
  latest.current = text;
  const behind = shown < text.length;

  useEffect(() => {
    if (!live && !behind) return;
    let frame = 0;
    const step = () => {
      setShown((n) => {
        const all = latest.current;
        if (n >= all.length) return n;
        return Math.min(
          all.length,
          n + Math.max(2, Math.ceil((all.length - n) / 10)),
        );
      });
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [live, behind]);

  return [text.slice(0, shown), live || behind];
}

// begun says a reply streaming in has something to show yet.
export const begun = (text = "") => !!tidy(text.trimStart()).trim();

// tidy leaves out what a reply streaming in hasn't finished writing, so
// its markdown never flashes as plain marks: an open bold, struck or code
// span is closed; a link shows its text until its address is done; and a
// line that's only a list or heading mark, or a table's top before the
// line under it, waits. Inside an open code block, everything is code.
// For a reply that's done, nothing waits: what's there shows.
function tidy(text: string, done = false): string {
  const fences = [...text.matchAll(/^ {0,3}(```|~~~).*/gm)];
  if (fences.length % 2) return text;
  // Only the last paragraph can be unfinished, and never code that's closed.
  const last = fences.at(-1);
  const gap = text.lastIndexOf("\n\n");
  const cut = Math.max(
    gap < 0 ? 0 : gap + 2,
    last ? last.index + last[0].length : 0,
  );
  const head = text.slice(0, cut);
  let tail = text.slice(cut);

  // A table's top waits until the line under it says it's a table.
  if (
    !done &&
    /^ {0,3}\|/.test(tail) &&
    !/^ {0,3}\|? *:?-+:? *\|/m.test(tail)
  ) {
    return head.trimEnd();
  }
  tail = unlinked(tail);
  // A last line that's only a mark, or one and the start of its box or of
  // bold text.
  if (!done) {
    tail = tail.replace(
      /(^|\n)[ \t]*([-*+]|\d+[.)]|#{1,6}|>)([ \t]+(\[[ xX]\][ \t]*)?[*_~`]*)?$/,
      "$1",
    );
  }
  // An open code span closes; outside code, so do bold and struck text.
  if ((tail.match(/`/g)?.length ?? 0) % 2) {
    return head + (tail.endsWith("`") ? tail.slice(0, -1) : tail + "`");
  }
  const plain = tail.replace(/`[^`]*`/g, "");
  for (const mark of ["**", "~~"]) {
    if (plain.split(mark).length % 2 === 0) {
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
  const at = text.indexOf("[", Math.max(line, text.lastIndexOf("]") + 1));
  return at < 0 ? text : bare(at, text.length);
}
