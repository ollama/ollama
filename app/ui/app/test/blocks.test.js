import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mock, test } from "node:test";
import { loadPage } from "./page.js";

const chat = { id: "chat", status: "working", mode: "ask" };
const vite = await loadPage(async ({ op }) =>
  op === "chat.open" ? { chat, blocks: [], seq: 0 } : null,
);
const React = createRequire(import.meta.url)("react");
mock.method(React, "useSyncExternalStore", (_, snapshot) => snapshot());
const { renderToStaticMarkup } = await import("react-dom/server");
const { openChat } = await vite.ssrLoadModule("/src/store.ts");
const { Thread } = await vite.ssrLoadModule("/src/Blocks.tsx");
await openChat(chat.id);

const render = (...blocks) =>
  renderToStaticMarkup(React.createElement(Thread, { chat, blocks }));
const command = {
  id: "first",
  kind: "tool",
  name: "bash",
  args: { command: "make test" },
  time: Date.now() - 5000,
};

test("shell approvals show the requested time limit", () => {
  const ask = { ...command, state: "waiting" };
  assert.doesNotMatch(render(ask), /timeout/);
  for (const [name, timeout, label] of [
    ["bash", 900, "15m"],
    ["powershell", "75", "1m15s"],
  ]) {
    const html = render({ ...ask, name, args: { ...ask.args, timeout } });
    assert.ok(html.includes(`${label} timeout`));
    assert.ok(html.includes("make test"));
  }
});

test("collapsed steps show output and Stop only for the running command", () => {
  const next = {
    ...command,
    id: "next",
    state: "queued",
    args: { command: "make install" },
  };
  const live = render(
    { ...command, state: "running", output: "started" },
    next,
  );
  assert.match(live, /make test/);
  assert.match(live, /started/);
  assert.match(live, />Stop</);
  const queued = render({ ...command, state: "done" }, next);
  assert.match(queued, /Queued to run/);
  assert.doesNotMatch(queued, />Stop</);
});
