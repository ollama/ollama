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

test("translation prompts follow the surrounding language", () => {
  for (const [text, direction] of [
    ["Translate مرحبا", "ltr"],
    ["Translate “صباح الخير”", "ltr"],
    ['What does "איך קוראים לך" mean?', "ltr"],
    ["ترجم Hello", "rtl"],
    ['ترجم "Good morning"', "rtl"],
    ["“مرحبا بالعالم”", "rtl"],
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(sent.includes(`dir="${direction}"`), sent);
    assert.ok(render(text).includes(`<p dir="${direction}">`), text);
  }
});

test("translation rows don't reverse the column order as a table grows", () => {
  const table = "| Button | Translation |\n|---|---|\n| Save | حفظ |";
  for (const text of [table, table + "\n| Open | فتح ملف جديد |"]) {
    const html = render(text, true);
    assert.match(html, /<div class="table-wrap" dir="ltr"><table dir="ltr">/);
    assert.match(html, /<td dir="ltr">Save<\/td><td dir="rtl">حفظ<\/td>/);
  }
  const rtl = render(
    "| الزر | الترجمة |\n|---|---|\n| افتح | Open a file from disk |",
  );
  assert.match(rtl, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
});

test("commands in sent messages are shown but don't determine direction", () => {
  for (const [text, direction] of [
    ["شغّل `ollama run gemma3 --verbose`", "rtl"],
    ["شغّل\n\n```sh\nollama run gemma3 --verbose\n```", "rtl"],
    ["~~~sh\nollama run gemma3 --verbose\n~~~\nشغّل", "rtl"],
    ["Run `echo مرحبا بالعالم`", "ltr"],
  ]) {
    const html = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(html.includes(`dir="${direction}"`), html);
    assert.ok(html.includes(text));
  }
});

test("sent messages ignore code spans with matching runs of backticks", () => {
  for (const [text, direction] of [
    ["شغّل ``ollama run``", "rtl"],
    ["شغّل ```echo `hello` world```", "rtl"],
    ["Run ``echo `مرحبا` بالعالم``", "ltr"],
    ["شغّل ``ollama run`", "ltr"],
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(sent.includes(`dir="${direction}"`), sent);
    assert.ok(sent.includes(text));
    assert.ok(render(text).includes(`<p dir="${direction}">`), text);
  }
});

test("formulas in sent messages stay visible without setting the direction", () => {
  for (const [text, direction] of [
    ["ما معنى $x + y = z$؟", "rtl"],
    ["اشرح $$x + y = z$$", "rtl"],
    ["اشرح \\(x + y = z\\)", "rtl"],
    ["اشرح \\[x + y = z\\]", "rtl"],
    ["اشرح\n\n$$\nx + y = z\n$$", "rtl"],
    ["Explain $\\text{أهلا بكم في الدرس}$", "ltr"],
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(sent.includes(`dir="${direction}"`), sent);
    assert.ok(sent.includes(text));
  }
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

test("quotes and paragraphs inside a list have their own direction", () => {
  const arabic = render(
    "1. استخدم الخطوات التالية لبدء التشغيل:\n\n   > Hello, world!\n\n2. شغّل البرنامج.",
  );
  assert.match(arabic, /<ol dir="rtl">/);
  assert.match(arabic, /<blockquote dir="ltr">\s*<p dir="ltr">Hello, world!/);

  const english = render(
    "1. The original text goes here.\n\n   الترجمة العربية هنا.\n\n2. Save the result.",
  );
  assert.match(english, /<ol dir="ltr">/);
  assert.match(english, /<p dir="rtl">الترجمة العربية هنا\./);
});

test("a growing translation leaves the list markers next to the instructions", () => {
  const start = "1. Copy this message.\n\n   > أهلاً";
  const quote = start + " بكم في لقاء القراءة الأسبوعي في المكتبة.";
  const full = quote + "\n\n2. Send the invitation.";
  for (const text of [start, quote, full]) {
    const html = render(text, true);
    assert.match(html, /<ol dir="ltr">/);
    assert.match(html, /<blockquote dir="rtl">/);
  }
  assert.match(render(full), /<ol dir="ltr">/);

  const arabic = render(
    "- **انسخ** الرسالة.\n  > Please join us at the library on Thursday evening.\n- أرسلها.",
  );
  assert.match(arabic, /<ul dir="rtl">/);
  assert.match(arabic, /<blockquote dir="ltr">/);
});

test("tables and nested lists don't set the outer list direction", () => {
  const table = render(
    "1. Copy.\n\n   | الزر | الترجمة |\n   |---|---|\n   | افتح | فتح ملف جديد |\n\n2. Save.",
  );
  assert.match(table, /<ol dir="ltr">/);
  assert.match(table, /<table dir="rtl">/);
  const nested = render(
    "1. Choose.\n   - العربية\n   - فارسی\n   - اردو\n2. Save.",
  );
  assert.match(nested, /<ol dir="ltr">/);
  assert.match(nested, /<ul dir="ltr">/);
});

test("a table can contain cells that read the other way", () => {
  const html = render(
    "| البند | القيمة |\n|---|---|\n| البريد | a@example.com |",
  );
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<td dir="rtl">البريد<\/td>/);
  assert.match(html, /<td dir="ltr">.*a@example\.com/);
});

test("numeric tables use the surrounding direction for column spacing", () => {
  const html = render(
    "> هذه قائمة الأرقام\n>\n> | 1 | 2 | 3 |\n> |---|---|---|\n> | 4 | 5 | 6 |",
  );
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<td>4<\/td><td>5<\/td><td>6<\/td>/);
});

test("top-level numeric tables follow the preceding paragraph", () => {
  const table = "| 1 | 2 | 3 |\n|---|---|---|\n| 4 | 5 | 6 |";
  const text = `Here are the results.\n\nهذه هي النتائج\n\n${table}\n\nIn English\n\n${table}`;
  const html = render(text);
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<div class="table-wrap" dir="ltr"><table dir="ltr">/);
  // A long reply can split into separately rendered pieces as it streams.
  const long = render("النتائج ".repeat(150) + "\n\n" + table, true);
  assert.match(long, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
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

test("a formula KaTeX can't render is still left-to-right", () => {
  const html = render("المعادلة هي $$\\frac{a + b + c + d$$");
  assert.match(html, /<p dir="rtl">/);
  assert.match(html, /<span class="katex-error"[^>]* dir="ltr">/);
});

test("direction includes the image description displayed in place of an image", () => {
  const html = render("![مثال باللغة العربية](example.png) USB");
  assert.match(html, /<p dir="rtl"><span>مثال باللغة العربية<\/span> USB/);
  assert.doesNotMatch(html, /<img|example\.png/);
});
