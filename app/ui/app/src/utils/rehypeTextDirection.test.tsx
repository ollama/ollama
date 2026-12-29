import { renderToStaticMarkup } from "react-dom/server";
import Markdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { describe, expect, it } from "vitest";
import rehypeTextDirection, { estimateDirection } from "./rehypeTextDirection";

const render = (markdown: string) =>
  renderToStaticMarkup(
    <Markdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex, rehypeTextDirection]}
    >
      {markdown}
    </Markdown>,
  );

describe("estimateDirection", () => {
  it.each([
    ["مرحبا بالعالم", "rtl"],
    ["שלום עולם", "rtl"],
    ["سلام دنیا", "rtl"],
    ["یہ اردو ہے", "rtl"],
    ["ܫܠܡܐ ܥܠܡܐ", "rtl"],
    ["ދިވެހި ބަސް", "rtl"],
    ["𞤀𞤣𞤤𞤢𞤥", "rtl"],
    ["ﻣﺮﺣﺒﺎ", "rtl"],
    ["Hello world", "ltr"],
    ["你好，世界", "ltr"],
    ["Ollama هو برنامج مفتوح المصدر", "rtl"],
    ["The word مرحبا means hello", "ltr"],
    ["123 - 456", undefined],
    ["", undefined],
  ])("%s -> %s", (text, expected) => {
    expect(estimateDirection(text)).toBe(expected);
  });
});

describe("rehypeTextDirection", () => {
  it("sets direction per block in mixed-language responses", () => {
    const html = render(
      "Here is the translation:\n\n## العنوان\n\nمرحبا بالعالم",
    );

    expect(html).toContain('<p dir="ltr">Here is the translation:</p>');
    expect(html).toContain('<h2 dir="rtl">العنوان</h2>');
    expect(html).toContain('<p dir="rtl">مرحبا بالعالم</p>');
  });

  it("gives a list and its nested lists a single direction", () => {
    const html = render("1. الخطوة الأولى هنا\n2. VPN\n   - الخطوة الثانية");

    expect(html).toContain('<ol dir="rtl">');
    expect(html).toContain('<ul dir="rtl">');
    expect(html).not.toContain('dir="ltr"');
  });

  it("sets direction on tables and their cells", () => {
    const html = render(
      "| البند | القيمة |\n|---|---|\n| البريد | a@example.com |",
    );

    expect(html).toContain('<table dir="rtl">');
    expect(html).toContain('<td dir="rtl">البريد</td>');
    expect(html).toMatch(/<td dir="ltr">.*a@example\.com/);
  });

  it("keeps code left-to-right and ignores it when detecting direction", () => {
    const html = render("شغّل `ollama run gemma3 --verbose --nowordwrap`");

    expect(html).toContain('<p dir="rtl">');
    expect(html).toContain('<code dir="ltr">');
  });

  it("keeps math left-to-right", () => {
    const html = render("المعادلة هي $$x + y = z$$");

    expect(html).toContain('<p dir="rtl">');
    expect(html).toMatch(/<span class="katex" dir="ltr">/);
  });
});
