// Vite loads the page's store, and go plays Go.

import assert from "node:assert/strict";
import { after, beforeEach, test } from "node:test";
import { createServer } from "vite";

const chat = (id, more) => ({ id, title: id, updated: "2026-01-01", ...more });
const go = {
  "chat.open": ({ id }) => ({
    chat: chat(id, { incognito: id.startsWith("ghost") }),
    blocks: [],
    seq: 0,
  }),
};
const asked = [];

const postMessage = async ({ op, args }) => {
  asked.push(op);
  return go[op]?.(args) ?? null;
};
const nothing = () => {};
Object.assign(globalThis, {
  window: globalThis,
  webkit: { messageHandlers: { ollama: { postMessage } } },
  addEventListener: nothing,
  location: { search: "" },
  document: { documentElement: { dataset: {} }, getElementById: () => null },
  localStorage: { getItem: () => null, setItem: nothing },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  matchMedia: () => ({ matches: true }),
  CSS: { supports: () => false },
});

const vite = await createServer({
  configFile: false,
  logLevel: "error",
  appType: "custom",
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const page = await vite.ssrLoadModule("/src/store.ts");

const photo = { name: "photo.png", data: "AAAA" };
beforeEach(async () => {
  for (const id of ["a", "b"]) page.draft(id, { text: "", files: [] });
  await page.openChat("a");
});

test("files still being read when another chat opens go to the first", async () => {
  let read;
  const added = page.addFiles(new Promise((r) => (read = r)));
  await page.openChat("b");
  page.draft("b", { text: "for b" });
  read([photo]);
  await added;
  assert.deepEqual(page.draftOf("a"), { text: "", files: [photo] });
  assert.deepEqual(page.draftOf("b"), { text: "for b", files: [] });
});

test("a message that couldn't be sent goes back to its chat", async () => {
  let fail;
  go["chat.send"] = () => new Promise((_, reject) => (fail = reject));
  const sent = page.send("hello", [photo]);
  await page.openChat("b");
  page.draft("a", { text: "and this" });
  fail(new Error("no"));
  await sent;
  assert.deepEqual(page.draftOf("a"), {
    text: "hello\n\nand this",
    files: [photo],
  });
  assert.deepEqual(page.draftOf("b"), { text: "", files: [] });
});

test("stopping a reply gives back only what's still waiting", async () => {
  go["chat.stop"] = () => [{ id: "q1", text: "later", files: [photo] }];
  page.draft("a", { text: "typing" });
  const stopped = page.stop("a");
  await page.openChat("b");
  await stopped;
  assert.deepEqual(page.draftOf("a"), {
    text: "later\n\ntyping",
    files: [photo],
  });
  assert.deepEqual(page.draftOf("b"), { text: "", files: [] });
});

test("undoing a deletion gives back what was still waiting", async () => {
  go["chat.restore"] = () => [{ id: "q1", text: "later", files: [photo] }];
  page.draft("a", { text: "typing" });
  await page.remove("a");
  await page.openChat("b");
  await page.undo();
  assert.equal(page.get().open.chat.id, "a");
  assert.deepEqual(page.draftOf("a"), {
    text: "later\n\ntyping",
    files: [photo],
  });
});

test("a deletion is final only when its Undo offer ends", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const forgotten = [];
  go["chat.forget"] = ({ id }) => forgotten.push(id);
  await page.remove("a");
  await page.undo();
  t.mock.timers.tick(7000);
  assert.deepEqual(forgotten, []);

  await page.remove("a");
  assert.deepEqual(forgotten, []);
  await page.remove("b");
  await new Promise(setImmediate);
  assert.deepEqual(forgotten, ["a"]);
  t.mock.timers.tick(7000);
  await new Promise(setImmediate);
  assert.deepEqual(forgotten, ["a", "b"]);
});

test("an incognito chat's unsent message goes with it", async () => {
  await page.openChat("ghost");
  page.draft("ghost", { text: "a secret", files: [photo] });
  await page.openChat("a");
  assert.deepEqual(page.draftOf("ghost"), { text: "", files: [] });
});

test("nothing comes back to an incognito chat that's closed", async () => {
  let read, fail;
  go["chat.send"] = () => new Promise((_, reject) => (fail = reject));
  await page.openChat("ghost 2");
  const sent = page.send("a secret");
  const added = page.addFiles(new Promise((r) => (read = r)));
  await page.openChat("a");
  read([photo]);
  fail(new Error("no"));
  await Promise.all([sent, added]);
  assert.deepEqual(page.draftOf("ghost 2"), { text: "", files: [] });
});

test("a chat is listed once something's said, whatever it's named", () => {
  const listed = (more) => {
    ollama.event({ type: "chat.changed", chat: chat("c", more) });
    return page.get().chats.some((c) => c.id === "c");
  };
  assert.equal(listed({ title: "New chat", empty: true }), false);
  assert.equal(listed({ title: "New chat", status: "working" }), true);
  assert.equal(listed({ title: "New chat" }), true);
});

test("opening a chat asks for nothing to be done in it", async () => {
  asked.length = 0;
  await page.openChat("b");
  assert.deepEqual(asked, ["chat.open"]);
});
