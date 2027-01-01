import assert from "node:assert/strict";
import { after, test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const { plugins } = await vite.ssrLoadModule("/src/markup.ts");

function render(text, live = false) {
  return renderToStaticMarkup(
    createElement(ReactMarkdown, {
      children: text,
      remarkPlugins: plugins(text, live),
      rehypePlugins: [rehypeKatex],
    }),
  );
}

// KaTeX includes the original TeX in each rendered formula.
const formulas = (html) =>
  Array.from(
    html.matchAll(/<annotation [^>]*>([^<]*)<\/annotation>/g),
    (m) => m[1],
  );

const url = "https://example.org/$file$/index";
const href = 'href="' + url + '"';

test("trailing Arabic and Urdu punctuation stays outside a bare URL", () => {
  for (const live of [true, false]) {
    for (const [address, prefix, suffix] of [
      ["https://example.org", "", "،"],
      ["https://example.org/docs?id=12", "(", ")،"],
      ["https://example.org/wiki/Plan_(A)", "(", ")،"],
      ["www.example.org/docs", "", "،"],
      ["https://example.org/docs", "", "؟"],
      ["https://example.org/docs?id=12", "", "؛"],
      ["www.example.org/docs", "", "۔"],
      ["https://example.org/wiki/Plan_(A)", "(", ")؟"],
      ["https://example.org/docs", "", "؟،"],
    ]) {
      const dest = address.startsWith("www.") ? "http://" + address : address;
      assert.equal(
        render(`راجع ${prefix}${address}${suffix} ثم تابع`, live),
        `<p>راجع ${prefix}<a href="${dest}">${address}</a>${suffix} ثم تابع</p>`,
      );
    }
  }
});

test("trailing CJK punctuation stays outside a bare URL", () => {
  for (const live of [true, false]) {
    for (const suffix of ["。", "、", "，", "！", "？", "；", "：", "！？"]) {
      assert.equal(
        render(`请访问 https://example.org/docs${suffix}`, live),
        `<p>请访问 <a href="https://example.org/docs">https://example.org/docs</a>${suffix}</p>`,
      );
    }
    assert.equal(
      render("参照 (www.example.org/wiki/Plan_(A))。", live),
      '<p>参照 (<a href="http://www.example.org/wiki/Plan_(A)">www.example.org/wiki/Plan_(A)</a>)。</p>',
    );
  }
});

test("punctuation in URL data, explicit links and code stays intact", () => {
  const path = "https://example.org/a";
  for (const live of [true, false]) {
    assert.equal(
      render(`${path}،b،`, live),
      `<p><a href="${path}%D8%8Cb">${path}،b</a>،</p>`,
    );
    assert.equal(
      render(`[docs](${path}،) <${path}،> \`${path}،\``, live),
      `<p><a href="${path}%D8%8C">docs</a> <a href="${path}%D8%8C">${path}،</a> <code>${path}،</code></p>`,
    );
    assert.equal(
      render(`See ${path}%D8%8C, then ${path},b.`, live),
      `<p>See <a href="${path}%D8%8C">${path}%D8%8C</a>, then <a href="${path},b">${path},b</a>.</p>`,
    );
    assert.equal(
      render(`${path}。b。 [文档](${path}。) <${path}。>`, live),
      `<p><a href="${path}%E3%80%82b">${path}。b</a>。 <a href="${path}%E3%80%82">文档</a> <a href="${path}%E3%80%82">${path}。</a></p>`,
    );
  }
});

test("brackets, URLs and email addresses inside TeX stay in the formula", () => {
  for (const tex of [
    "T[f](x)",
    "E[X](t)",
    "\\mathcal{F}[f](\\xi)",
    "T[f](x) + T[g](y)",
    "\\text{user@example.com}",
    "\\text{https://example.org}",
  ]) {
    for (const live of [false, true]) {
      for (const source of ["\\(" + tex + "\\)", "$" + tex + "$"]) {
        const html = render(source + " and [docs](" + url + ")", live);
        assert.deepEqual(formulas(html), [tex]);
        assert.equal(html.match(/<a /g)?.length, 1);
        assert.ok(html.includes(href));
      }
    }
  }
  assert.deepEqual(formulas(render("$T[f][x]$\n\n[x]: " + url)), ["T[f][x]"]);
});

test("math in a link label keeps the destination and reference identifier", () => {
  for (const live of [true, false]) {
    for (const label of [
      "[See $x$](" + url + ")",
      "[$x$]",
      "[$x$][]",
      "[$x$][key]",
    ]) {
      const id = label.endsWith("[key]") ? "key" : "$x$";
      const html = render(label + "\n\n[" + id + "]: " + url, live);
      assert.ok(html.includes(href));
      assert.deepEqual(formulas(html), ["x"]);
    }
    for (const text of [url, "<" + url + ">", "[docs][d]\n\n[d]: " + url]) {
      const html = render(text, live);
      assert.ok(html.includes(href));
      assert.deepEqual(formulas(html), []);
    }
  }
});

test("code in quotes, lists and nested fences stays literal until the block ends", () => {
  for (const [source, literal] of [
    ["````md\n```js\n$x$\n```\n````", "```js\n$x$\n```"],
    ["~~~md\n```\n~~~js\n    ~~~\n$x$\n  ~~~~  ", "```\n~~~js\n    ~~~\n$x$"],
    ['> ```sh\n> echo "$HOME/${USER}"\n> ```', 'echo "$HOME/${USER}"'],
    ["- ```js\n  $x$\n  ```", "$x$"],
    ["    sed 's/\\(.*\\)/\\1/' file", "sed 's/\\(.*\\)/\\1/' file"],
  ]) {
    for (const live of [true, false]) {
      const html = render(source + "\n\nThen $y$.", live);
      const escaped = renderToStaticMarkup(literal);
      assert.ok(html.includes(escaped + "\n</code>"), html);
      assert.deepEqual(formulas(html), ["y"]);
    }
  }
  const literal = "```py\nx ** 2\nvalues = [1\n$unfinished";
  const open = "Example\n\n````md\n" + literal;
  assert.ok(render(open, true).includes(literal + "\n</code>"));
  const closed = render(open + "\n```\n````\n\n**Next", true);
  assert.ok(closed.endsWith("<p><strong>Next</strong></p>"));
});

test("a code span takes precedence over links and math as each character arrives", () => {
  for (const ticks of ["`", "``"]) {
    for (const code of [
      "[label](https://example.org)",
      "curl https://example.org/",
      "$T[f](x)$",
      "x ** 2",
      "echo\n$x$",
    ]) {
      const start = "Use " + ticks;
      for (let i = 1; i <= code.length; i++) {
        const part = code.slice(0, i);
        const value = part.replace(/\n$/, "").replace("\n", " ");
        assert.equal(
          render(start + part, true),
          "<p>Use <code>" + value + "</code></p>",
        );
      }
      assert.equal(
        render(start + code + ticks.slice(1), true),
        render(start + code + ticks),
      );
    }
  }
  assert.deepEqual(formulas(render("Use `echo\n\nThen $y$.", true)), ["y"]);
  for (const live of [true, false]) {
    assert.equal(render("``a`b``", live), "<p><code>a`b</code></p>");
    assert.equal(
      render("Type `[label](` then enter a URL.", live),
      "<p>Type <code>[label](</code> then enter a URL.</p>",
    );
    assert.deepEqual(formulas(render("`$x$` then $y$.", live)), ["y"]);
  }
});

test("a cut-off link shows its label and ordinary brackets stay literal", () => {
  for (const live of [true, false]) {
    assert.equal(
      render("See [the guide](https://example.org/gu", live),
      "<p>See the guide</p>",
    );
    const label = render(
      "See [the $T[f](x)$ guide](https://example.org/gu",
      live,
    );
    assert.deepEqual(formulas(label), ["T[f](x)"]);
    assert.doesNotMatch(label, /<a |https:/);
    assert.ok(label.endsWith(" guide</p>"));
    assert.equal(
      render("The interval is [0, 1).", live),
      "<p>The interval is [0, 1).</p>",
    );
  }
  assert.equal(render("Open with ["), "<p>Open with [</p>");
});

test("prices and shell variables stay literal while unfinished math waits", () => {
  const plain = "It costs $5 and $10. Try $HOME/$USER.";
  for (const live of [true, false])
    assert.equal(render(plain, live), "<p>" + plain + "</p>");
  for (const partial of ["$T[f](x)", "\\(x", "\\[x", "$$x"]) {
    assert.equal(render("Given " + partial, true), "<p>Given</p>");
  }
  assert.equal(render("$$\nx", true), "");
  for (const source of ["\\[x\\]", "\\(x\\)", "$$x$$", "$$\nx\n$$"]) {
    assert.match(render(source), /class="katex-display"/);
  }
});

test("a dollar sign in parentheses isn't part of a formula", () => {
  const text = "The price ($) and the cost ($) are listed.";
  for (const live of [true, false]) {
    assert.equal(render(text, live), "<p>" + text + "</p>");
    const table = render(
      "| Price ($) | Cost ($) |\n|---|---|\n| $5 | A ($) |",
      live,
    );
    assert.match(table, /<th>Price \(\$\)<\/th><th>Cost \(\$\)<\/th>/);
    assert.match(table, /<td>\$5<\/td><td>A \(\$\)<\/td>/);
  }
  assert.equal(render("The price ($) is", true), "<p>The price ($) is</p>");
  assert.deepEqual(formulas(render("so ($x$) and ($f(x)$)")), ["x", "f(x)"]);
  for (const live of [true, false]) {
    assert.deepEqual(formulas(render("Use $($ and $)$ as delimiters.", live)), [
      "(",
      ")",
    ]);
  }
});

test("a bar in a formula never adds a column to a table header or row", () => {
  for (const header of ["Symbol", "$P(A|B)$"]) {
    const table =
      "| " + header + " | Description |\n| --- | --- |\n| $|x|$ | Norm |";
    for (const live of [true, false]) {
      const html = render(table, live);
      assert.ok(html.startsWith("<table><thead><tr><th>"));
      assert.ok(html.includes("<th>Description</th>"));
      assert.ok(html.endsWith("<td>Norm</td></tr></tbody></table>"));
      const math = formulas(html);
      assert.equal(math.at(-1), "|x|");
      if (header !== "Symbol") assert.equal(math[0], "P(A|B)");
    }
  }
});

test("a formula is drawn as written in a table, near one or in a list", () => {
  const table = "| Name | Value |\n|---|---|\n| one | 1 |";
  for (const tex of [
    "\\begin{array}{|c|c|} a & b \\end{array}",
    "\\left|x\\right|",
    "\\text{a|b}",
  ]) {
    for (const math of ["$" + tex + "$", "\\[" + tex + "\\]"]) {
      for (const text of [
        math + "\n\n" + table,
        math + "\n" + table,
        table.replace("Name", math),
        table.replace("one", math),
      ]) {
        for (const live of [true, false]) {
          const html = render(text, live);
          assert.deepEqual(formulas(html), [tex.replace("&", "&amp;")]);
          assert.match(html, /<table>/);
          assert.doesNotMatch(html, /katex-error/);
        }
      }
    }
  }
  const cut = render(
    "\\[\n\\begin{array}{c|c}\na & b \\\\\n- c & d\n\\end{array}\n\\]",
  );
  assert.doesNotMatch(cut, /katex-error|<ul>/);
});

test("a formula on its own line keeps display style next to prose", () => {
  for (const live of [true, false]) {
    for (const math of ["$$x^2$$", "\\(x^2\\)"]) {
      assert.match(
        render("Before\n" + math + "\nAfter", live),
        /class="katex-display"/,
      );
      for (const source of [
        "Before " + math + " after",
        "1. " + math,
        "> " + math,
      ]) {
        assert.doesNotMatch(render(source, live), /class="katex-display"/);
      }
    }
  }
});

test("a math block in a quote appears as soon as its fence closes", () => {
  for (const prefix of ["> ", "> > "]) {
    const open = prefix + "$$\n" + prefix + "x^2\n" + prefix + "$";
    assert.deepEqual(formulas(render(open, true)), []);
    assert.deepEqual(formulas(render(open + "$", true)), ["x^2"]);
    assert.equal(render(open + "$", true), render(open + "$"));
  }
});

test("an operator at the start of a line can continue a formula", () => {
  for (const live of [true, false]) {
    const html = render("Add \\(a\n+ b\\) here.", live);
    assert.deepEqual(formulas(html), ["a + b"]);
    assert.doesNotMatch(html, /<ul>/);
  }
});

test("a new paragraph can start with a number while streaming", () => {
  assert.equal(render("Steps\n\n12) Go", true), render("Steps\n\n12) Go"));
  assert.equal(render("Answer\n\n12", true), render("Answer\n\n12"));
  assert.equal(render("Answer\n\n12\n", true), render("Answer\n\n12"));
  assert.equal(render("Answer\n\n12"), "<p>Answer</p>\n<p>12</p>");
  assert.equal(render("12", true), "<p>12</p>");
  assert.equal(render("- 12", true), render("- 12"));
});

test("streaming cleanup only touches the unfinished paragraph", () => {
  assert.equal(render("Use `", true), "<p>Use</p>");
  assert.equal(render("Use **bold", true), "<p>Use <strong>bold</strong></p>");
  assert.equal(render("Use **bold"), "<p>Use **bold</p>");
  assert.equal(render("\\*\\*bold", true), "<p>**bold</p>");
  assert.equal(render("- [ ] first\n- [x] ", true), render("- [ ] first"));
  assert.equal(
    render("~~was `x`", true),
    "<p><del>was <code>x</code></del></p>",
  );
  assert.equal(render("Earlier\n\n| Heading |", true), "<p>Earlier</p>");
  assert.equal(
    render("Given $x\n\nNext", true),
    "<p>Given $x</p>\n<p>Next</p>",
  );
});
