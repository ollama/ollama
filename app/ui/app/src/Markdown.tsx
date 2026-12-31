import { memo, useEffect, useRef, useState, type ComponentProps } from "react";
import ReactMarkdown, {
  type Components,
  type ExtraProps,
} from "react-markdown";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import { Guard } from "./Guard";
import { Highlight } from "./Highlight";
import rehypeTextDirection, { type Language } from "./direction";
import { plugins } from "./markup";
import { CopyButton } from "./ui";

// These stay the same from one drawing to the next, so a reply streaming in
// keeps the links and code it has rather than making them again. A formula
// that can't be drawn shows as it was written.
const formulas = { errorColor: "inherit", strict: false, maxSize: 40 };
const components: Components = {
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
  pre: Code,
  // A wide table scrolls from its first column, on the right for RTL.
  table: ({ node, children, dir }) => (
    <div className="table-wrap" dir={dir}>
      <table dir={dir} className={columns(node) > 5 ? "many" : undefined}>
        {children}
      </table>
    </div>
  ),
  code: ({ className, children, dir }) => {
    const language = className?.match(/language-(\S+)/)?.[1];
    return (
      <code dir={dir}>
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
function Code({ children, dir }: ComponentProps<"pre">) {
  const pre = useRef<HTMLPreElement>(null);
  return (
    <div className="code group/code">
      <pre ref={pre} dir={dir}>
        {children}
      </pre>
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
// arrive, with unfinished markup hidden. A link cut off mid-address shows
// only its label, even if the reply stops there.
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
  const languages = useRef<Language[]>([]);
  return (
    <div className="md" dir="auto">
      <Guard
        instead={
          <p dir="auto" className="whitespace-pre-wrap">
            {text}
          </p>
        }
      >
        {pieces(moving ? shown : text).map((piece, i, all) => (
          <Piece
            key={i}
            text={piece}
            live={moving && i === all.length - 1}
            at={i}
            languages={languages.current}
          />
        ))}
      </Guard>
    </div>
  );
});

// Piece is a part of a reply, drawn again only as it changes. Each notes the
// language it ends in, for the next one to go on with.
const Piece = memo(function Piece({
  text,
  live,
  at,
  languages,
}: {
  text: string;
  live: boolean;
  at: number;
  languages: Language[];
}) {
  return (
    <ReactMarkdown
      remarkPlugins={plugins(text, live)}
      // Once formulas are drawn, their letters can be left out of the count.
      rehypePlugins={[
        [rehypeKatex, formulas],
        [
          rehypeTextDirection,
          languages[at - 1],
          (language: Language) => (languages[at] = language),
        ],
      ]}
      components={components}
    >
      {text}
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
  if (
    text.length < enough ||
    whole.test(text.slice(text.lastIndexOf("\n") + 1))
  )
    return [text];
  const out: string[] = [];
  let from = 0;
  let fence = "";
  let formula = false;
  let empty = false;
  let heading = -1;
  for (let at = 0, end; (end = text.indexOf("\n", at)) >= 0; at = end + 1) {
    const line = text.slice(at, end);
    // One in a list may go on with it.
    const starts = empty && /^(?![-*+](\s|$)|\d+[.)])\S/.test(line);
    if (starts && !fence && !formula && at - from >= enough) {
      // A heading takes its direction from the paragraph below it. When
      // they straddle the boundary, start the next piece at the heading.
      const split = heading > from ? heading : at;
      out.push(text.slice(from, split));
      from = split;
    }
    empty = !line.trim();
    if (!empty) heading = /^#{1,6}\s/.test(line) ? at : -1;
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
