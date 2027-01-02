import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";
import { loadPage } from "./page.js";

const vite = await loadPage();

test("the composer and the sent message read in the same direction", async (t) => {
  // Server rendering only needs the current store snapshot. Set up the hook
  // before the page imports React so we can render the actual composer.
  const React = createRequire(import.meta.url)("react");
  t.mock.method(React, "useSyncExternalStore", (_, snapshot) => snapshot());
  const { renderToStaticMarkup } = await import("react-dom/server");
  const { draft } = await vite.ssrLoadModule("/src/store.ts");
  const { Composer } = await vite.ssrLoadModule("/src/Composer.tsx");
  const { Sent } = await vite.ssrLoadModule("/src/Blocks.tsx");
  for (const [text, dir] of [
    ["Ollama هو برنامج", "rtl"],
    ["لخص https://example.org https://example.com", "rtl"],
    ["Translate مرحبا", "ltr"],
    ["Translate: السلام عليكم", "ltr"],
    ["اشرح هذا الكود:\n```js\nconst value = read();\n```", "auto"],
  ]) {
    draft("", { text, files: [] });
    const form = renderToStaticMarkup(
      React.createElement(Composer, { scroller: { current: null } }),
    );
    const sent = renderToStaticMarkup(React.createElement(Sent, { text }));
    assert.ok(form.includes(`id="composer" dir="${dir}"`), text);
    assert.ok(sent.includes(`dir="${dir}"`), text);
  }
});

test("files and skills are offered after a skill", async () => {
  const { word } = await vite.ssrLoadModule("/src/Commands.tsx");
  for (const [text, kind, typed, from] of [
    ["look at @ma", "@", "ma", 8],
    ["/review look at @ma", "@", "ma", 16],
    ["/code-review look at @ma", "@", "ma", 21],
    ["/review @", "@", "", 8],
    ["/review and /te", "/", "te", 12],
    ["/rev", "/", "rev", 0],
    ["/model ", "model", "", 0],
    ["/model hf.co/unsloth/ge", "model", "hf.co/unsloth/ge", 0],
    ["/skills import cl", "skills", "import cl", 0],
  ]) {
    assert.deepEqual(word(text, text.length), { kind, typed, from }, text);
  }
});
