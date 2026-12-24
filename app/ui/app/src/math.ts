// Models write formulas as TeX: \[ \] or $$ $$ on lines of their own, and
// \( \) or $ $ in a sentence. math has them all as $$, the one form that's
// read as a formula, outside code. A lone $ is money, unless what's between
// two of them starts and ends without a space and no letter or digit is
// against them from outside, so "$5 and $10" and "$HOME/$USER" stay as they
// are. While a reply streams in, a formula shows once it's whole.
const code =
  /(^ {0,3}(?:```|~~~)[\s\S]*?(?:^ {0,3}(?:```|~~~)[^\n]*$|$(?![\s\S]))|`[^`\n]*`)/gm;

export function math(text: string, live: boolean): string {
  if (!/[$\\]/.test(text)) return text;
  const parts = text.split(code);
  const out = parts.map((part, i) => {
    // Every other part is code.
    if (i % 2) return part;
    part = part
      .replace(
        /^([ \t]*)\$\$([^$]+)\$\$[ \t]*$/gm,
        (all, indent: string, tex: string) =>
          /^\s*\n[\s\S]*\n\s*$/.test(tex) ? all : block(tex, indent),
      )
      .replace(
        /(^[ \t]*)?\\\[([\s\S]+?)\\\]/gm,
        (_, indent: string | undefined, tex: string) => block(tex, indent),
      )
      .replace(/\\\(([\s\S]+?)\\\)/g, (_, tex: string) => line(tex))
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
