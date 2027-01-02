import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { beforeEach, test } from "node:test";
import { loadPage } from "./page.js";

const go = {};
const vite = await loadPage(async ({ op, args }) => go[op]?.(args) ?? null);
const React = createRequire(import.meta.url)("react");

beforeEach((t) => {
  // Server rendering only needs the current store snapshot. Set up the hook
  // before the page imports React so we can render the actual composer.
  t.mock.method(React, "useSyncExternalStore", (_, snapshot) => snapshot());
});

test("the composer and the sent message read in the same direction", async () => {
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

test("double-clicking Stop doesn't send the restored attachment to a cloud model", async () => {
  const { renderToStaticMarkup } = await import("react-dom/server");
  const page = await vite.ssrLoadModule("/src/store.ts");
  const { Composer } = await vite.ssrLoadModule("/src/Composer.tsx");

  // Read the current button on each click. Stop can turn into Send immediately.
  function click(label, detail) {
    let button;
    function find(node) {
      if (!React.isValidElement(node)) return;
      if (node.type === "button" && node.props["aria-label"] === label)
        button = node;
      React.Children.forEach(node.props.children, find);
    }
    function Probe() {
      find(Composer({ scroller: { current: null }, onSend() {} }));
      return null;
    }
    renderToStaticMarkup(React.createElement(Probe));
    assert.ok(button, label);
    button.props.onClick({ detail });
  }

  go["chat.open"] = () => ({
    chat: { id: "a", status: "working", model: "old" },
    blocks: [],
  });
  go["app.state"] = () => ({ host: {}, prefs: { model: "old" } });
  await page.refreshState();
  await page.openChat("a");
  const save = Promise.withResolvers();
  go["prefs.set"] = async ({ prefs }) => {
    if (prefs.model === "local") await save.promise;
    return { host: {}, prefs };
  };
  const sent = [];
  go["chat.send"] = ({ model }) => sent.push(model);

  const local = page.pickModel({ name: "local" });
  await new Promise(setImmediate);
  const draft = {
    text: "read this",
    files: [{ name: "report.pdf", data: "AAAA" }],
  };
  page.draft("a", draft);
  click("Send", 1);
  const cloud = page.pickModel({ name: "next:cloud", cloud: true });
  click("Stop", 1);
  click("Send", 2);
  save.resolve();
  await Promise.all([local, cloud]);
  await new Promise(setImmediate);
  assert.equal(page.selectedModel(page.get()), "next:cloud");
  assert.deepEqual(sent, []);
  assert.deepEqual(page.draftOf("a"), draft);
});
