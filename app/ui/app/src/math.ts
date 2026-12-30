// Models write formulas as TeX: \[ \] or $$ $$ on lines of their own, and
// \( \) or $ $ in a sentence. math has them all as $$, the one form that's
// read as a formula, outside code. A lone $ is money, unless what's between
// two of them starts and ends without a space and no letter or digit is
// against them from outside, so "$5 and $10" and "$HOME/$USER" stay as they
// are. While a reply streams in, a formula shows once it's whole.
export function math(text: string, live: boolean): string {
  if (!/[$\\]/.test(text)) return text;
  const parts = splitCode(text);
  const out = parts.map((part, i) => {
    // Every other part is code.
    if (i % 2) return part;
    part = between(between(part, "[", "]", block), "(", ")", line);
    part = part
      .replace(
        /^([ \t]*)\$\$([^$]+)\$\$[ \t]*$/gm,
        (all, indent: string, tex: string) =>
          /^\s*\n[\s\S]*\n\s*$/.test(tex) ? all : block(tex, indent),
      )
      .replace(
        /(^|[^\\$\w])\$(?![\s$])((?:\\.|[^$\\\n])*?[^\s\\])\$(?![\w$])/gm,
        (_, before: string, tex: string) => before + line(tex),
      );
    if (!live || i !== parts.length - 1) return part;
    // What's open at the end waits.
    const open = [part.lastIndexOf("\\["), part.lastIndexOf("\\(")];
    if ((part.split("$$").length - 1) % 2) open.push(part.lastIndexOf("$$"));
    // So does one in a sentence, but not a price or a name such as $PATH.
    open.push(part.search(/(?<![\\$\w])\$(?![\s$\d]|[A-Z]{2})[^$\n]{0,200}$/));
    const at = Math.max(...open);
    return at < 0 ? part : part.slice(0, at);
  });
  return out.join("");
}

// A Markdown example can contain shorter fences or fences of the other kind.
// Until a matching fence closes the block, even a partial reply is all code.
function splitCode(text: string): string[] {
  const parts: string[] = [];
  let fence = "";
  let from = 0;
  for (const match of text.matchAll(/^ {0,3}(`{3,}|~{3,}).*|`[^`\n]*`/gm)) {
    const [span, mark] = match;
    if (fence) {
      if (!mark?.startsWith(fence) || span.trim() !== mark) continue;
      fence = "";
    } else {
      parts.push(text.slice(from, match.index));
      from = match.index;
      if (mark) {
        fence = mark;
        continue;
      }
    }
    const end = match.index + span.length;
    parts.push(text.slice(from, end));
    from = end;
  }
  parts.push(text.slice(from));
  return parts;
}

// between draws what's between each \[ and \], or \( and \). With nothing to
// close one, there are no more to look for.
function between(
  text: string,
  open: string,
  close: string,
  draw: (tex: string, indent?: string) => string,
): string {
  let out = "";
  let from = 0;
  for (let at = -2; ;) {
    at = text.indexOf("\\" + open, at + 2);
    const end = at < 0 ? -1 : text.indexOf("\\" + close, at + 2);
    if (end < 0) return out + text.slice(from);
    // The second of two backslashes is a new line in a formula.
    if (text[at - 1] === "\\" || end === at + 2) continue;
    let start = at;
    while (start > from && /[ \t]/.test(text[start - 1])) start--;
    const alone = open === "[" && (start === 0 || text[start - 1] === "\n");
    out +=
      text.slice(from, alone ? start : at) +
      draw(text.slice(at + 2, end), alone ? text.slice(start, at) : undefined);
    from = end + 2;
    at = end;
  }
}

// One in a list's step stays in it, by its indent.
const block = (tex: string, indent = "") => {
  const lines = ["$$", ...tex.trim().split("\n"), "$$"];
  return `\n${lines.map((l) => indent + l.trim()).join("\n")}\n`;
};

// In a table, a | would end the cell.
const line = (tex: string) => {
  const one = tex.trim().replace(/\s*\n\s*/g, " ");
  return `$$${one.replace(/(?<!\\)\|/g, "\\vert ")}$$`;
};

// apart changes a text with its formulas out of the way.
export function apart(text: string, change: (text: string) => string): string {
  const kept: string[] = [];
  const bare = text.replace(/\$\$[\s\S]*?\$\$/g, (tex) => {
    kept.push(tex);
    return `\uE000${kept.length - 1}\uE001`;
  });
  return change(bare).replace(
    /\uE000(\d+)\uE001/g,
    (_, n: string) => kept[Number(n)],
  );
}
