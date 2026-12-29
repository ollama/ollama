import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { loadPage } from "./page.js";

const vite = await loadPage();
const { estimateDirection } = await vite.ssrLoadModule("/src/direction.ts");
const { Markdown } = await vite.ssrLoadModule("/src/Markdown.tsx");
const { Sent } = await vite.ssrLoadModule("/src/Blocks.tsx");

const render = (text, live = false) =>
  renderToStaticMarkup(createElement(Markdown, { text, live }));

test("direction follows the words in a message, even with a Latin name first", () => {
  for (const [text, expected] of [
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
  ]) {
    assert.equal(estimateDirection(text), expected, text);
  }
});

test("sent messages use the same direction as replies", () => {
  const text = "Ollama هو برنامج مفتوح المصدر";
  assert.match(
    renderToStaticMarkup(createElement(Sent, { text })),
    /dir="rtl"/,
  );
  assert.match(render(text), /<p dir="rtl">/);
});

test("each block in a streaming reply has its own direction", () => {
  const html = render(
    "Here is the translation:\n\n## العنوان\n\nمرحبا بالعالم",
    true,
  );
  assert.match(html, /<div class="md" dir="auto">/);
  assert.match(html, /<p dir="ltr">Here is the translation:<\/p>/);
  assert.match(html, /<h2 dir="rtl">العنوان<\/h2>/);
  assert.match(html, /<p dir="rtl">مرحبا بالعالم<\/p>/);
});

test("nested lists keep the parent list's direction", () => {
  const html = render("1. الخطوة الأولى هنا\n2. VPN\n   - Settings");
  assert.match(html, /<ol dir="rtl">/);
  assert.match(html, /<ul dir="rtl">/);
  assert.doesNotMatch(html, /dir="ltr"/);
});

test("a table can contain cells that read the other way", () => {
  const html = render(
    "| البند | القيمة |\n|---|---|\n| البريد | a@example.com |",
  );
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<td dir="rtl">البريد<\/td>/);
  assert.match(html, /<td dir="ltr">.*a@example\.com/);
});

test("code stays left-to-right and doesn't affect surrounding text", () => {
  const html = render(
    "> شغّل `ollama run gemma3 --verbose`\n>\n> ```\n> a b c d\n> ```",
  );
  assert.match(html, /<blockquote dir="rtl">/);
  assert.match(html, /<p dir="rtl">/);
  assert.match(html, /<code dir="ltr">ollama run/);
  assert.match(html, /<pre dir="ltr">/);
});

test("formulas stay left-to-right and don't affect surrounding text", () => {
  const html = render("المعادلة هي $$x + y = z$$");
  assert.match(html, /<p dir="rtl">/);
  assert.match(html, /<span class="katex" dir="ltr">/);
});
