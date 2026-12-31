import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { loadPage } from "./page.js";

const vite = await loadPage();
const { estimateDirection, messageDirection } =
  await vite.ssrLoadModule("/src/direction.ts");
const { Markdown, pieces } = await vite.ssrLoadModule("/src/Markdown.tsx");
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
    ["Translate: السلام عليكم ورحمة الله", "ltr"],
    ["translate to english: مرحبا بكم في المكتبة", "ltr"],
    ["What does السلام عليكم ورحمة الله وبركاته mean?", "ltr"],
    ["Translate to English: مرحبا بكم في المكتبة", "ltr"],
    [
      "In Arabic, **السلام عليكم ورحمة الله وبركاته** means “Peace be upon you.”",
      "ltr",
    ],
    ["Translate “صباح الخير”", "ltr"],
    ['What does "איך קוראים לך" mean?', "ltr"],
    ["ترجم Hello", "rtl"],
    ['ترجم "Good morning"', "rtl"],
    ["“مرحبا بالعالم”", "rtl"],
    ['MacBook 14" مقاس الشاشة', "rtl"],
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(sent.includes(`dir="${direction}"`), sent);
    assert.ok(render(text).includes(`<p dir="${direction}">`), text);
  }
});

test("Latin names and commands can still introduce an Arabic sentence", () => {
  for (const text of [
    "Apple macOS هو نظام تشغيل",
    "Visual Studio Code هو محرر نصوص مجاني مفتوح المصدر.",
    "GPT-4o mini هو نموذج صغير",
    "Ollama run هو أمر يستخدم لتشغيل النماذج.",
    "The Beatles فرقة موسيقية بريطانية",
    'Ollama "local chat" هو برنامج محلي',
    "Ollama https://example.org هو برنامج محلي",
  ]) {
    assert.equal(messageDirection(text), "rtl", text);
    assert.match(render(text), /<p dir="rtl">/, text);
  }
});

test("a bilingual list stays on the same side as each word arrives", () => {
  for (const [intro, words, dir] of [
    [
      "Some words",
      "1. Hello – مرحبا\n2. Yes – نعم\n3. No – لا\n4. Thanks – شكراً",
      "ltr",
    ],
    [
      "بعض الكلمات",
      "1. مرحبا – Hello\n2. نعم – Yes\n3. لا – No\n4. شكراً – Thanks",
      "rtl",
    ],
    [
      "Some words",
      "1. Welcome – أهلاً وسهلاً\n2. Goodbye – مع السلامة\n3. Thank you – شكراً",
      "ltr",
    ],
    [
      "بعض الكلمات",
      "1. شكراً – Thank you very much\n2. كيف حالك؟ – How are you today?",
      "rtl",
    ],
    [
      "الخطوات",
      "1. ثبّت Docker Desktop\n2. افتح Visual Studio Code\n3. ابدأ",
      "rtl",
    ],
    ["بعض الكلمات", "1. Hello – أهلاً وسهلاً بك\n2. نعم\n3. شكراً", "ltr"],
    ["Some words", "1. شكراً – Thank you very much\n2. Yes\n3. No", "rtl"],
  ]) {
    const text = intro + "\n\n" + words;
    for (let end = text.indexOf("1. ") + 4; end <= text.length; end++) {
      const html = render(text.slice(0, end), true);
      assert.ok(html.includes(`<ol dir="${dir}">`), html);
    }
    assert.ok(render(text).includes(`<ol dir="${dir}">`));
  }
});

test("a translation doesn't change direction while the quote is open", () => {
  for (const [start, quote, end, dir] of [
    ['The phrase "', "السلام عليكم ورحمة الله", '" means peace.', "ltr"],
    ["It means “", "שלום לכם חברים", "” in Hebrew.", "ltr"],
    ["معنى «", "a very good morning", "» هنا", "rtl"],
    ["The phrase '", "السلام عليكم ورحمة الله", "' means peace.", "ltr"],
    ["It means ‘", "שלום לכם חברים", "’ in Hebrew.", "ltr"],
    ["معنى '", "I don't know what it's for", "' هنا", "rtl"],
  ]) {
    const text = start + quote + end;
    for (let i = start.length; i <= text.length; i++) {
      const html = render(text.slice(0, i), true);
      assert.ok(html.includes(`<p dir="${dir}">`), html);
    }
  }
});

test("an RTL sentence doesn't move while a Latin name arrives", () => {
  for (const text of [
    "ثبّت Docker Desktop ثم شغّل البرنامج",
    "התקן Visual Studio Code ואז הפעל את התוכנה",
    'חברת ארה"ב Cloud Services פועלת',
  ]) {
    for (let end = 1; end <= text.length; end++)
      assert.equal(estimateDirection(text.slice(0, end)), "rtl", text);
  }
});

test("a greeting in bold doesn't reverse the explanation around it", () => {
  for (const opening of ["The Arabic phrase", "The phrase", "In Arabic,"]) {
    const text =
      opening +
      " **السلام عليكم ورحمة الله وبركاته** means “Peace, mercy, and blessings be upon you.”";
    for (let end = 1; end <= text.length; end++) {
      const part = text.slice(0, end);
      assert.match(render(part, true), /<p dir="ltr">/, part);
      assert.equal(messageDirection(part), "ltr", part);
    }
    assert.match(render(text), /<p dir="ltr">.*<strong>السلام/);
  }
  assert.match(render("**السلام عليكم ورحمة الله وبركاته**"), /<p dir="rtl">/);
  assert.match(render("Ollama **هو برنامج مفتوح المصدر**"), /<p dir="rtl">/);
  assert.match(
    render("הביטוי **good morning to all of you** פירושו ״בוקר טוב״"),
    /<p dir="rtl">/,
  );
});

test("an English article can introduce a translation without markup", () => {
  for (const opening of ["The phrase", "An example", "A greeting"]) {
    const text =
      opening + " السلام عليكم ورحمة الله وبركاته means peace be upon you.";
    for (let end = opening.length; end <= text.length; end++) {
      const part = text.slice(0, end);
      assert.equal(messageDirection(part), "ltr", part);
      assert.match(render(part, true), /<p dir="ltr">/, part);
    }
  }
});

test("each line of a message goes its own way when they differ", () => {
  for (const [text, dir] of [
    ["Translate to English:\n\nمرحبا بكم في المكتبة.", "auto"],
    ["ترجم إلى العربية:\n\nWelcome to the library.", "auto"],
    ["مرحبا\nOllama هو برنامج", "rtl"],
    ["لخص:\nhttps://example.org/a", "rtl"],
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.ok(sent.includes(`dir="${dir}"`), sent);
  }
});

test("a message the parser can't read still has a direction", () => {
  const text = "مرحبا `a`\n\n" + ">".repeat(5000) + " x";
  assert.doesNotThrow(() => messageDirection(text));
});

test("a table doesn't join the text before it in a long reply", () => {
  const formula = "\\[\\begin{array}{c|c} a & b \\end{array}\\]\n\n";
  const table = "| Name | Value |\n|---|---|\n| one | 1 |";
  const text = formula + "Some prose. ".repeat(100) + "\n\n" + table;
  assert.equal(pieces(text).length, 2);
  assert.doesNotMatch(render(text), /katex-error/);
});

test("a balanced paragraph starting with a name follows the preceding prose", () => {
  const sentence = "Ollama يدعم نماذج AI";
  assert.match(render("هذه التفاصيل\n\n" + sentence), /<p dir="rtl">Ollama/);
  assert.match(render("Some details\n\n" + sentence), /<p dir="ltr">Ollama/);
  const long = "التفاصيل ".repeat(150) + "\n\n" + sentence;
  for (const suffix of ["", "\n"]) {
    assert.match(render(long + suffix, true), /<p dir="rtl">Ollama/);
  }
});

test("URLs don't outweigh the words of a message", () => {
  for (const text of [
    "لخص https://example.org/a https://example.com/b",
    "לסכם www.example.org www.example.com",
    "لخص <https://example.org/a> (https://example.com/b)",
  ]) {
    const sent = renderToStaticMarkup(createElement(Sent, { text }));
    assert.match(sent, /dir="rtl"/);
    assert.match(render(text), /<p dir="rtl">/);
  }
  assert.match(
    render("See [the guide](https://example.org) هنا"),
    /<p dir="ltr">/,
  );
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

test("inline commands follow the prose and fenced code gets its own lines", () => {
  for (const [text, direction] of [
    ["شغّل `ollama run gemma3 --verbose`", "rtl"],
    ["شغّل\n\n```sh\nollama run gemma3 --verbose\n```", "auto"],
    ["~~~sh\nollama run gemma3 --verbose\n~~~\nشغّل", "auto"],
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
    ["شغّل ``ollama run gemma3 --verbose`", "ltr"],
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
    ["اشرح\n\n$$\nx + y = z\n$$", "auto"],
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
    "| البند | القيمة |\n|---|---|\n| البريد | a@example.com |\n| النظام | Windows Server على جهازك |",
  );
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<td dir="rtl">البريد<\/td>/);
  assert.match(html, /<td dir="ltr">.*a@example\.com/);
  assert.match(html, /<td dir="rtl">Windows Server/);
});

test("numeric tables use the surrounding direction for column spacing", () => {
  const html = render(
    "> هذه قائمة الأرقام\n>\n> | 1 | 2 | 3 |\n> |---|---|---|\n> | 4 | 5 | 6 |",
  );
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<td dir="ltr">4<\/td>/);
});

test("signed numbers read left-to-right inside right-aligned Arabic columns", () => {
  const html = render(
    "| الوصف | التغيير | القيمة | النسبة |\n|:---|---|:---:|---:|\n| الخميس | -5 | +7 | -12% |\n| USD | 1 | 2 | 3% |",
  );
  // A column without a side of its own lines up with the start of the table.
  assert.match(html, /<th dir="rtl">الوصف/);
  assert.match(html, /<td dir="rtl">الخميس/);
  assert.match(html, /<td dir="ltr">USD/);
  assert.match(html, /<td dir="ltr">-5/);
  assert.match(html, /<td dir="ltr" style="text-align:center">\+7/);
  assert.match(html, /<td dir="ltr" style="text-align:right">-12%/);
  const english = render("| Label | Change |\n|:---|---:|\n| Today | -5 |");
  assert.match(english, /<td dir="ltr">Today/);
  assert.match(english, /<td dir="ltr" style="text-align:right">-5/);
});

test("numeric paragraphs and lists follow the preceding text", () => {
  assert.match(render("Answer\n\n42", true), /<p dir="ltr">42<\/p>/);
  const answer = "النتيجة\n\n42";
  assert.doesNotMatch(render(answer, true), /42/);
  for (const html of [render(answer + "\n", true), render(answer)])
    assert.match(html, /<p dir="rtl"><bdi dir="ltr">42<\/bdi><\/p>/);
  for (const intro of ["هذه هي النتائج", "النتائج ".repeat(150)]) {
    const html = render(
      intro +
        "\n\n123 456\n\n1. -100\n2. +200\n\nHere are the same results in English\n\n789\n\n- 10",
      true,
    );
    assert.match(html, /<p dir="rtl"><bdi dir="ltr">123 456<\/bdi><\/p>/);
    assert.match(html, /<ol dir="rtl">\s*<li><bdi dir="ltr">-100<\/bdi>/);
    assert.match(html, /<p dir="ltr">789<\/p>\s*<ul dir="ltr">/);
  }
});

test("Latin names keep their own order inside an RTL list", () => {
  const text =
    "أشهر اللغات:\n\n- بايثون\n- C++\n- Visual Studio Code\n- C#\n- **GraphQL**";
  const html = render(text);
  assert.match(html, /<ul dir="rtl">/);
  for (const name of [
    "C++",
    "Visual Studio Code",
    "C#",
    "<strong>GraphQL</strong>",
  ])
    assert.ok(html.includes(`<bdi dir="ltr">${name}</bdi>`), html);
});

test("a blank line between items keeps each label with its marker", () => {
  const label = "1. Hello – أهلاً وسهلاً بك";
  const more = "\n\n2. Another greeting";
  for (let end = 1; end <= more.length; end++) {
    const html = render(label + more.slice(0, end), true);
    assert.match(html, /<ol dir="ltr">/);
    assert.doesNotMatch(html, /<p dir="rtl">Hello/);
  }
  const rtl = render("- العربية\n\n- C++\n\n  An English explanation.");
  assert.match(rtl, /<p dir="rtl"><bdi dir="ltr">C\+\+<\/bdi>/);
  assert.match(rtl, /<p dir="ltr">An English explanation/);
});

test("a Latin heading or paragraph starts on the left even after RTL text", () => {
  for (const intro of ["إليك الترجمة:\n\n", "טקסט ".repeat(250) + "\n\n"]) {
    for (const [prefix, text, expected] of [
      ["# ", "Healthy Habits", /<h1 dir="ltr">H/],
      ["### ", "React", /<h3 dir="ltr">R/],
      ["### ", "1. C++", /<h3 dir="ltr">1\. C/],
      ["", "How are you?", /<p dir="ltr">H/],
      ["", "Open the Settings app.", /<p dir="ltr">O/],
    ]) {
      for (let end = text.search(/\p{L}/u) + 1; end <= text.length; end++) {
        const part = intro + prefix + text.slice(0, end);
        assert.match(render(part, true), expected, part);
      }
      assert.match(render(intro + prefix + text + "\n\nلغة سريعة."), expected);
    }
  }
});

test("English stays on the left of a reply that's about another language", () => {
  const html = render(
    "Two ways to say it:\n\n### Casual\n\nمرحبا، كيف حالك؟\n\n### Formal\n\nالسلام عليكم.\n\nA shorter one:\n\n- مرحبا\n\n**مرحبا** (marhaban) means hello.",
  );
  assert.equal(html.match(/<h3 dir="ltr">/g)?.length, 2);
  assert.match(html, /<p dir="ltr">A shorter one:/);
  assert.match(html, /<p dir="ltr"><strong>مرحبا<\/strong> \(marhaban\)/);
});

test("the title of a text in English goes with the text", () => {
  const html = render(
    "إليك المقال:\n\n# Healthy Habits\n\nHealthy habits are small things we do every day.",
  );
  assert.match(html, /<h1 dir="ltr">Healthy Habits/);
});

test("an unquoted translation doesn't move its English introduction", () => {
  for (const text of [
    "What does كيف حالك اليوم mean?",
    "Translate: السلام عليكم ورحمة الله",
    "Good morning — صباح الخير يا صديقي",
    "In Arabic, السلام عليكم ورحمة الله وبركاته means “Peace be upon you.”",
    "Que signifie السلام عليكم ورحمة الله en français ?",
  ]) {
    for (let end = 1; end <= text.length; end++)
      assert.match(render(text.slice(0, end), true), /<p dir="ltr">/, text);
    assert.match(render(text), /<p dir="ltr">/, text);
  }
});

test("English steps after Arabic prose stay on the left from the first character", () => {
  const intro = "إليك قائمة بالخطوات:\n\n";
  const steps =
    "1. Open the Settings app.\n2. Click the button.\n3. Quit the program.";
  // The native app showed "Ope" on the right, then jumped left at "Open t".
  for (let end = 1; end <= steps.length; end++) {
    const part = steps.slice(0, end);
    const html = render(intro + part, true);
    if (end <= "1. ".length) {
      assert.doesNotMatch(html, /<li>|1/, part);
    } else {
      assert.match(html, /<ol dir="ltr">\s*<li>O/, part);
    }
  }
  assert.match(render(intro + steps), /<ol dir="ltr">/);
  assert.match(render(intro + "Open the Settings app."), /<p dir="ltr">Open/);
  for (const label of [
    "`npm install` installs dependencies.",
    "✅ Open Settings.",
  ]) {
    for (let end = 1; end <= label.length; end++) {
      const html = render(intro + "1. " + label.slice(0, end), true);
      assert.doesNotMatch(html, /<ol dir="rtl">\s*<li>/, label.slice(0, end));
    }
    assert.match(render(intro + "1. " + label), /<ol dir="ltr">/);
  }
});

test("a leading check mark waits for the first word of a list", () => {
  const start = "إليك الخطوات:\n\n1. ✅";
  assert.doesNotMatch(render(start, true), /<li>/);
  assert.match(render(start + " ا", true), /<ol dir="rtl">\s*<li>✅ ا/);
  assert.match(render(start + " O", true), /<ol dir="ltr">\s*<li>✅ O/);
  assert.match(render(start + "\n", true), /<li>✅/);
  assert.match(render(start), /<li>✅/);
});

test("a numeric prefix after Arabic waits for the first letter or a newline", () => {
  for (const [prefix, start] of [
    ["2026 ", /<p dir="ltr">2026 R/],
    ["### 1. ", /<h3 dir="ltr">1\. R/],
    ["1. 2 ", /<ol dir="ltr">\s*<li>2 R/],
  ]) {
    const text = "النتائج\n\n" + prefix;
    assert.doesNotMatch(render(text, true), /[12]/);
    assert.match(render(text + "R", true), start);
    assert.match(render(text + "\n", true), /[12]/);
  }
  const items = "النتائج\n\n1. 123\n2. ";
  assert.match(render(items, true), /123/);
  assert.match(render(items + "`npm`", true), /123[\s\S]*npm/);
});

test("a Latin bullet starts on the left whether it becomes a name or a sentence", () => {
  const intro = "إليك القائمة:\n\n";
  for (const list of [
    "- Open Settings.\n- Try again.",
    "- Visual Studio Code\n- Docker Desktop",
  ]) {
    for (let end = 3; end <= list.length; end++) {
      const part = list.slice(0, end);
      assert.match(
        render(intro + part, true),
        /<ul dir="ltr">\s*<li>[OV]/,
        part,
      );
    }
    assert.match(render(intro + list), /<ul dir="ltr">/);
  }
});

test("splitting a long reply doesn't separate an English heading from its text", () => {
  const intro = "مرحبا ".repeat(164);
  const text =
    intro +
    "\n\n# Healthy Habits\n\nHealthy habits are small things we do every day.";
  for (const suffix of ["", "\n", "\n\nHere is one example.\n"]) {
    for (const live of [true, false]) {
      const html = render(text + suffix, live);
      assert.match(html, /<h1 dir="ltr">Healthy Habits<\/h1>/);
      assert.match(html, /<p dir="ltr">Healthy habits/);
    }
  }
});

test("a number after a label keeps its sign and the label its colon", () => {
  const html = render(
    "- **السعر**: 500\n- **الخصم**: -10%\n- **الهاتف** (+1 555-0100)\n- **الأرقام**: 1, 2.\n- **اللغة**: **Python** 3.12",
  );
  assert.match(html, /<\/strong>: <bdi dir="ltr">500<\/bdi>/);
  assert.match(html, /<\/strong>: <bdi dir="ltr">-10%<\/bdi>/);
  assert.match(html, /<\/strong> \(<bdi dir="ltr">\+1 555-0100<\/bdi>\)/);
  assert.match(html, /<bdi dir="ltr">1<\/bdi>, <bdi dir="ltr">2<\/bdi>\./);
  assert.match(html, /<strong>Python<\/strong> 3\.12/);
});

test("top-level numeric tables follow the preceding paragraph", () => {
  const table = "| 1 | 2 | 3 |\n|---|---|---|\n| 4 | 5 | 6 |";
  const text = `Here are the results.\n\nهذه هي النتائج\n\n${table}\n\nIn English\n\n${table}`;
  const html = render(text);
  assert.match(html, /<div class="table-wrap" dir="rtl"><table dir="rtl">/);
  assert.match(html, /<div class="table-wrap" dir="ltr"><table dir="ltr">/);
  // A long reply is drawn in pieces, one of which can be all code.
  const code = "```\n" + "ollama run\n".repeat(100) + "```";
  const long = ["النتائج ".repeat(150), code, table].join("\n\n");
  assert.equal(pieces(long).length, 3);
  assert.match(
    render(long, true),
    /<div class="table-wrap" dir="rtl"><table dir="rtl">/,
  );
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
