import type { Link, PhrasingContent, Root } from "mdast";
import type {} from "micromark-extension-math";
import { markdownLineEnding } from "micromark-util-character";
import type {
  Construct,
  Extension,
  State,
  TokenType,
} from "micromark-util-types";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkParse from "remark-parse";
import { unified, type Plugin, type PluggableList } from "unified";
import { visit } from "unist-util-visit";

export function plugins(text: string, live: boolean): PluggableList {
  return [
    remarkGfm,
    [remarkMath, { singleDollarTextMath: false }],
    [reply, text, live],
  ];
}

export function parseMarkup(text: string, live: boolean) {
  return unified().use(remarkParse).use(plugins(text, live)).parse(text);
}

// A letter that looks like a bar.
const BAR = "\u01C0";

const reply: Plugin<[string, boolean], Root> = function (text, live) {
  const split: RegExpExecArray[] = [];
  this.data("micromarkExtensions")!.push(syntax(text, live, split));
  // Let remark-math distinguish a closing fence from an opener, even
  // inside a list or quote where the raw line starts with other markers.
  let openMath = false;
  this.data("fromMarkdownExtensions")!.push({
    enter: {
      mathFlowFence() {
        openMath = !this.data.mathFlowInside;
      },
    },
  });
  return (tree) => {
    // Markdown reads blocks first. If a table divider or list marker split
    // a formula, retry this piece without the line break and with letters for
    // the bars, then put the bars back.
    if (split.length) {
      for (const match of split.reverse()) {
        const tex = match[0]
          .replace(/(?<!\\)\|/g, BAR)
          .replace(/\r?\n[ \t]*(?=[+-]\s)/g, " ");
        text =
          text.slice(0, match.index) +
          tex +
          text.slice(match.index + match[0].length);
      }
      tree = parseMarkup(text, live);
      visit(tree, "inlineMath", (node) => {
        node.value = node.value.replaceAll(BAR, "|");
        node.data!.hChildren = [{ type: "text", value: node.value }];
      });
    }
    const end = text.trimEnd().length;
    visit(tree, (node, index, parent) => {
      if (node.type === "link" && parent && index !== undefined) {
        const tail = splitPunctuation(node);
        if (tail)
          parent.children.splice(index + 1, 0, { type: "text", value: tail });
      }
      if (node.type === "inlineMath") {
        const { start, end } = node.position!;
        const at = start.offset!;
        const mark = text.slice(at, at + 2);
        // One paragraph can span several lines. A list marker or quote
        // prefix on the same line keeps the formula inline.
        const alone =
          !text.slice(at - start.column + 1, at).trim() &&
          /^[ \t]*(?:\r?\n|$)/.test(text.slice(end.offset));
        if (mark === "\\[" || (alone && (mark === "$$" || mark === "\\("))) {
          node.data!.hProperties = { className: ["math-display"] };
        }
      }
      // Only the last block can be unfinished, including inside a quote or list.
      if (!live || !parent || (node.position?.end.offset ?? 0) < end) return;
      if (node.type === "math" && openMath) parent.children.pop();
      if (node.type === "listItem") {
        const first = node.children[0];
        const label =
          first?.type === "paragraph"
            ? text.slice(first.position!.start.offset)
            : "";
        // A leading symbol alone can't place the first marker yet.
        if (
          !first ||
          /^\[[ xX]\]\s*$/.test(label) ||
          (index === 0 && /^[^\p{L}\p{N}\r\n]+$/u.test(label))
        )
          parent.children.pop();
      }
      if (node.type === "paragraph") tidy(node.children, text);
      if (
        (node.type === "heading" || node.type === "paragraph") &&
        !node.children.length
      )
        parent.children.pop();
    });
    return tree;
  };
};

const autolinks = unified().use(remarkParse).use(remarkGfm);

function splitPunctuation(link: Link) {
  if (!/[،؛؟۔。、，！？；：]$/.test(link.url)) return;
  // Only a bare URL starts at its label. Respect explicit links and <URLs>.
  const label = link.children[0];
  if (
    label?.type !== "text" ||
    label.position?.start.offset !== link.position?.start.offset
  )
    return;

  // Let GFM find the boundary with ASCII punctuation. Keep balanced
  // parentheses in the URL but leave the closing ")" of "(url)؟" out.
  const block = autolinks.parse(link.url.replace(/[،؛؟۔。、，！？；：]/g, ","))
    .children[0];
  const bare = block?.type === "paragraph" && block.children[0];
  if (!bare || bare.type !== "link") return;
  const tail = link.url.slice(bare.url.length);
  if (!tail) return;
  link.url = link.url.slice(0, bare.url.length);
  label.value = label.value.slice(0, -tail.length);
  return tail;
}

// Extend an open bold or struck span over the remaining inline nodes.
function tidy(children: PhrasingContent[], text: string) {
  for (let i = children.length - 1; i >= 0; i--) {
    const part = children[i];
    if (part.type !== "text") continue;
    const { start, end } = part.position!;
    const raw = text.slice(start.offset, end.offset);
    if (children.length === 1 && !begun(raw)) {
      children.pop();
      return;
    }
    const open = /(?<!\\)(\*\*|~~)(\S.*)?$/.exec(raw);
    if (!open || !part.value.endsWith(open[0])) continue;
    part.value = part.value.slice(0, -open[0].length);
    const rest = children.splice(i + 1);
    if (open[2]) rest.unshift({ type: "text", value: open[2] });
    const type = open[1] === "**" ? "strong" : "delete";
    if (rest.length) children.push({ type, children: rest });
  }
  const last = children.at(-1);
  if (last?.type === "text") last.value = last.value.trimEnd();
}

// A heading, list item or table waits until there's something to show.
export function begun(text = ""): boolean {
  return (
    !!text.trim() &&
    !/^\s*(?:`{1,2}|\*\*|~~|[-*+>]|\d+[.)]|#{1,6}|\|[^\n]*)\s*$/.test(text)
  );
}

const content = {
  mathText: "mathTextData",
  codeText: "codeTextData",
  labelMarker: "chunkText",
} as const;

// Recognize TeX wherever Markdown allows inline syntax. A formula takes
// precedence over links in its contents, but never starts in code or a URL.
function syntax(
  source: string,
  live: boolean,
  split: RegExpExecArray[],
): Extension {
  // A pipe in a header can prevent GFM from recognizing the table at all.
  const table = /^[ \t>]*(?:\|[ \t]*:?-+|:?-+:?[ \t]*\|)/m.test(source);
  const dollar =
    /(?<![\\$\w])\$(?![\s$])((?:\\.|[^$\\\n])+?)(?<!\s)\$(?![\w$])/dy;
  const parens = /\\\(\s*(\S.*?)(?<!\s)\s*\\\)/dsy;
  const brackets = /\\\[\s*(\S.*?)(?<!\s)\s*\\\]/dsy;
  const dollars = [span(dollar)];
  const slashes = [span(parens), span(brackets)];
  if (live) {
    // Wait for unfinished math, except for prices and names like $PATH.
    const pending = /(?<![\\$\w])\$(?![\s$\d]|[A-Z]{2})[^$\n]{0,200}$/dy;
    dollars.push(span(pending), span(/\$\$(?:(?!\$\$).)*$/dsy));
    slashes.push(span(/\\[[(].*$/dsy));
  }
  // A reply can stop mid-address. Parse the label and omit the partial URL
  // before GFM can turn it into a working link.
  const address = /!?\[((?:[^\[\]\n]|\[[^\]\n]*\])*)\]\([^)\n]*\r?\n?$/dy;
  const link = span(address, "labelMarker");
  return {
    text: {
      33: link, // !
      36: dollars, // $
      91: link, // [
      92: slashes, // backslash
      96: live ? [span(/`+(.*?)`*$/dsy, "codeText")] : [], // backtick
    },
  };

  // A sticky pattern matches only at the parser's cursor. Its first capture
  // holds the content, if any. Markdown decides where the block ends.
  function span(
    pattern: RegExp,
    type: keyof typeof content = "mathText",
  ): Construct {
    return {
      // Prefer Markdown's own code span when the closing ticks have arrived.
      add: type === "codeText" ? "after" : "before",
      tokenize(effects, ok, nok) {
        pattern.lastIndex = this.now().offset;
        const match = pattern.exec(source);
        if (!match) return nok;
        const end = pattern.lastIndex;
        // The dollar in "Price ($)" can neither open nor close a formula.
        if (
          source.startsWith("($)", match.index - 1) ||
          source.startsWith("($)", end - 2)
        )
          return nok;
        const [from, to] = match.indices![1] ?? [-1, -1];
        // A delimiter has no visible content. A pending formula consists
        // entirely of a delimiter until its other end arrives.
        const outer = from === to ? "mathTextSequence" : type;
        effects.enter(outer);
        let token: TokenType | undefined;
        const read: State = (code) => {
          const at = this.now().offset;
          const done = at >= end || code === null;
          const next =
            at >= from && at < to ? content[type] : "mathTextSequence";
          if (token && (done || next !== token)) effects.exit(token);
          if (done) {
            const cut = at < end && !/^\r?\n?$/.test(source.slice(at));
            if (
              outer === "mathText" &&
              (cut
                ? /^[ \t]*(?:\||\r?\n[ \t]*[+-]\s)/.test(source.slice(at))
                : table && /(?<!\\)\|/.test(match[1]))
            )
              split.push(match);
            if (cut) return nok(code);
            effects.exit(outer);
            return ok(code);
          }
          if (token !== next) {
            effects.enter(
              next,
              next === "chunkText" ? { contentType: "text" } : undefined,
            );
            token = next;
          }
          effects.consume(code);
          // Each line must end on a token boundary.
          if (markdownLineEnding(code)) {
            effects.exit(next);
            token = undefined;
          }
          return read;
        };
        return read;
      },
    };
  }
}
