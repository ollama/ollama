// Vite loads the page's store, and go plays Go.

import assert from "node:assert/strict";
import { after, beforeEach, test } from "node:test";
import { createServer } from "vite";

const chat = (id, more) => ({
  id,
  title: id,
  mode: "ask",
  updated: "2026-01-01",
  ...more,
});
const go = {
  "chat.open": ({ id }) => ({
    chat: chat(id, {
      incognito: id.startsWith("ghost"),
      model: "local",
      effort: "low",
    }),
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
const files = await vite.ssrLoadModule("/src/files.ts");
const { markup } = await vite.ssrLoadModule("/src/markup.ts");

const photo = { name: "photo.png", data: "AAAA" };
beforeEach(async () => {
  for (const id of ["a", "b"]) page.draft(id, { text: "", files: [] });
  await page.openChat("a");
});

test("a late settings refresh cannot undo an opt-out on the next edit", async (t) => {
  t.after(() => {
    delete go["ollama.get"];
    delete go["ollama.set"];
  });
  for (const key of ["autoUpdate", "cloud", "expose"]) {
    let saved = {
      autoUpdate: true,
      cloud: true,
      expose: true,
      contextLength: 0,
    };
    let finish;
    const writes = [];
    go["ollama.get"] = () => {
      const old = saved;
      return new Promise((resolve) => (finish = () => resolve(old)));
    };
    go["ollama.set"] = ({ ollama }) => {
      writes.push(ollama);
      return (saved = { ...saved, ...ollama });
    };
    page.keep("ollama", saved);
    const stale = page.refresh("ollama");
    await page.setOllama({ [key]: false });
    finish();
    assert.equal((await stale)[key], false);
    await page.setOllama({ contextLength: 8192 });
    assert.equal(saved[key], false);
    assert.deepEqual(writes, [{ [key]: false }, { contextLength: 8192 }]);
  }
});

test("server edits and reset run in order even after a failed write", async (t) => {
  t.after(() => {
    delete go["ollama.set"];
    delete go["ollama.reset"];
  });
  const writes = [];
  let fail;
  go["ollama.set"] = ({ ollama }) => {
    writes.push(ollama);
    if (writes.length === 1) return new Promise((_, reject) => (fail = reject));
    return ollama;
  };
  go["ollama.reset"] = () => {
    writes.push("reset");
    return {};
  };
  const first = page.setOllama({ cloud: false });
  const second = page.setOllama({ cloud: true });
  const reset = page.setOllama("reset");
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(writes, [{ cloud: false }]);
  fail(new Error("failed to save"));
  await assert.rejects(first);
  await Promise.all([second, reset]);
  assert.deepEqual(writes, [{ cloud: false }, { cloud: true }, "reset"]);
});

test("changing approval mode only affects that chat, including with Shift+Tab", async (t) => {
  go["app.state"] = () => ({ prefs: { agent: true, model: "local" } });
  await page.refreshState();
  page.foundAuto("local", true);
  const modes = new Map();
  const open = go["chat.open"];
  t.after(() => {
    go["chat.open"] = open;
  });
  go["chat.open"] = ({ id }) => {
    const snap = open({ id });
    snap.chat.mode = modes.get(id) ?? "ask";
    return snap;
  };
  const writes = [];
  go["chat.mode"] = ({ id, mode }) => {
    writes.push([id, mode]);
    modes.set(id, mode);
    ollama.event({ type: "chat.changed", chat: go["chat.open"]({ id }).chat });
  };
  await page.openChat("one");
  await page.setMode("auto");
  page.foundAuto("previous model", false);
  assert.equal(page.autoWorks(page.get()), true);
  await page.openChat("two");
  assert.equal(page.get().open.chat.mode, "ask");
  await page.switchMode();
  await page.switchMode();
  await page.openChat("one");
  assert.equal(page.get().open.chat.mode, "auto");
  assert.deepEqual(writes, [
    ["one", "auto"],
    ["two", "auto"],
    ["two", "ask"],
  ]);
  assert.equal(page.get().app.prefs.mode, undefined);
});

test("Send waits for Ask in its chat while other chats can continue", async () => {
  go["app.state"] = () => ({ prefs: { agent: true, model: "local" } });
  await page.refreshState();
  await page.openChat("first approval");
  ollama.event({
    type: "chat.changed",
    chat: chat("first approval", { model: "local", mode: "auto" }),
  });
  let finish;
  go["chat.mode"] = ({ id, mode }) =>
    new Promise((resolve) => {
      finish = () => {
        ollama.event({
          type: "chat.changed",
          chat: chat(id, { model: "local", mode }),
        });
        resolve();
      };
    });
  const requests = [];
  go["chat.send"] = ({ id }) => requests.push(id);
  const picked = page.switchMode();
  const sent = page.send("wait for approval");
  await page.openChat("independent approval");
  await page.send("other");
  assert.deepEqual(requests, ["independent approval"]);
  finish();
  await Promise.all([picked, sent]);
  assert.deepEqual(requests, ["independent approval", "first approval"]);
  assert.equal(page.get().open.chat.id, "independent approval");
  assert.equal(
    page.get().chats.find((c) => c.id === "first approval").mode,
    "ask",
  );
});

test("a failed change to Ask keeps the draft out of Auto", async () => {
  go["app.state"] = () => ({ prefs: { agent: true, model: "local" } });
  await page.refreshState();
  ollama.event({
    type: "chat.changed",
    chat: chat("a", { model: "local", mode: "auto" }),
  });
  const sent = [];
  go["chat.mode"] = () => Promise.reject(new Error("couldn't change mode"));
  go["chat.send"] = (args) => sent.push(args);
  await Promise.all([page.setMode("ask"), page.send("private", [photo])]);
  assert.deepEqual(sent, []);
  assert.deepEqual(page.draftOf("a"), { text: "private", files: [photo] });
  assert.equal(page.get().open.chat.mode, "auto");
});

test("New Chat waits for a pending Auto choice before reusing an empty chat", async (t) => {
  go["app.state"] = () => ({ prefs: { agent: true, model: "local" } });
  await page.refreshState();
  const open = go["chat.open"];
  const create = go["chat.new"];
  t.after(() => {
    go["chat.open"] = open;
    go["chat.new"] = create;
  });
  let mode = "ask";
  const operations = [];
  go["chat.open"] = ({ id }) => ({
    chat: chat(id, { model: "local", empty: true, mode }),
    blocks: [],
    seq: 0,
  });
  go["chat.new"] = () => {
    mode = "ask";
    operations.push("new");
    return chat("empty", { mode, empty: true });
  };
  await page.openChat("empty");
  page.foundAuto("local", true);
  let finish;
  go["chat.mode"] = (args) =>
    new Promise((resolve) => {
      finish = () => {
        mode = args.mode;
        operations.push(mode);
        ollama.event({
          type: "chat.changed",
          chat: go["chat.open"](args).chat,
        });
        resolve();
      };
    });
  const change = page.setMode("auto");
  const next = page.newChat();
  await new Promise(setImmediate);
  finish();
  await Promise.all([change, next]);
  assert.deepEqual(operations, ["auto", "new"]);
  assert.equal(page.get().open.chat.mode, "ask");
});

test("a chat keeps its own model when another chat picks a cloud model", async () => {
  let prefs = { model: "local", effort: "low" };
  go["app.state"] = () => ({ prefs });
  go["prefs.set"] = (args) => {
    prefs = args.prefs;
    return { prefs };
  };
  const requests = [];
  go["chat.send"] = go["chat.compact"] = ({ id, model, effort }) =>
    requests.push([id, model, effort]);
  await page.refreshState();
  await page.openChat("first");
  await page.send("first", [photo]);
  await page.openChat("second");
  await page.pickModel({ name: "other:cloud", cloud: true });
  await page.send("second");
  await page.openChat("first");
  await page.refreshState();
  assert.equal(page.selectedModel(page.get()), "local");
  await page.send("continue");
  await page.compact();
  await page.openChat("second");
  assert.equal(page.selectedModel(page.get()), "other:cloud");
  assert.deepEqual(requests, [
    ["first", "local", "low"],
    ["second", "other:cloud", ""],
    ["first", "local", "low"],
    ["first", "local", "low"],
  ]);
});

test("a message waits for the model picked when it was sent", async () => {
  go["app.state"] = () => ({ prefs: { model: "old:cloud", effort: "high" } });
  await page.refreshState();
  await page.openChat("switch");
  const requests = [];
  go["chat.send"] = (args) => requests.push(args);
  let save;
  go["prefs.set"] = ({ prefs }) =>
    prefs.model === "local"
      ? new Promise((resolve) => (save = () => resolve({ prefs })))
      : { prefs };

  await page.pickModel({ name: "old:cloud", cloud: true });
  const picked = page.pickModel({ name: "local" });
  const sent = page.send("read this here", [photo]);
  await page.openChat("independent");
  const other = page.send("independent");
  const next = page.pickModel({ name: "next:cloud" });
  await new Promise(setImmediate);
  const beforeSave = requests.map((r) => [r.id, r.model]);
  save();
  await Promise.all([picked, sent, other, next]);
  assert.deepEqual(beforeSave, [["independent", "local"]]);
  assert.deepEqual(requests.slice(1), [
    {
      id: "switch",
      model: "local",
      effort: "",
      text: "read this here",
      files: [{ ...photo, path: undefined }],
    },
  ]);
  assert.equal(page.selectedModel(page.get()), "next:cloud");
  await page.openChat("switch");
  assert.equal(page.selectedModel(page.get()), "local");
});

test("a later pick in the same chat doesn't redirect a pending message", async () => {
  await page.openChat("rapid");
  go["app.state"] = () => ({ prefs: { model: "old:cloud" } });
  await page.refreshState();
  go["prefs.set"] = ({ prefs }) => ({ prefs });
  const models = [];
  go["chat.send"] = ({ model }) => models.push(model);
  page.pickModel({ name: "local" });
  const first = page.send("first");
  page.pickModel({ name: "next:cloud", cloud: true });
  await page.send("second");
  await first;
  assert.deepEqual(models, ["local", "next:cloud"]);
});

test("a failed model switch returns the draft without sending it", async () => {
  go["app.state"] = () => ({ prefs: { model: "old:cloud" } });
  await page.refreshState();
  go["prefs.set"] = ({ prefs }) => ({ prefs });
  await page.pickModel({ name: "old:cloud", cloud: true });
  go["prefs.set"] = () => Promise.reject(new Error("couldn't save the model"));
  const requests = [];
  go["chat.send"] = (args) => requests.push(args);
  page.pickModel({ name: "local" });
  const sent = page.send("private", [photo]);
  await page.openChat("b");
  await sent;
  assert.deepEqual(requests, []);
  assert.deepEqual(page.draftOf("a"), { text: "private", files: [photo] });
  assert.deepEqual(page.draftOf("b"), { text: "", files: [] });
});

test("an edit waits for a model named with /model to be found", async () => {
  go["app.state"] = () => ({ prefs: { model: "old:cloud" } });
  await page.refreshState();
  await page.openChat("edit");
  let found;
  go["model.find"] = () => new Promise((resolve) => (found = resolve));
  go["prefs.set"] = ({ prefs }) => ({ prefs });
  const edits = [];
  go["chat.edit"] = (args) => edits.push(args);

  const picked = page.pickModel("local");
  const edited = page.editMessage("first", "revise");
  await new Promise(setImmediate);
  const beforeLookup = edits.length;
  found([{ name: "local" }]);
  await Promise.all([picked, edited]);
  assert.equal(beforeLookup, 0);
  assert.deepEqual(edits, [
    { id: "edit", block: "first", text: "revise", model: "local", effort: "" },
  ]);
});

test("a typed model name never implicitly picks the cloud", async () => {
  go["prefs.set"] = ({ prefs }) => ({ prefs });
  const remote = { name: "huge:cloud", cloud: true };
  const local = { name: "huge", cloud: false };
  go["model.find"] = () => [remote, local];
  assert.equal(await page.pickModel("huge"), true);
  assert.equal(page.selectedModel(page.get()), "huge");
  assert.equal(await page.pickModel("huge:cloud"), true);
  assert.equal(page.selectedModel(page.get()), "huge:cloud");
  go["model.find"] = () => [{ name: "huge:local", cloud: false }];
  assert.equal(await page.pickModel("huge:local"), true);
  assert.equal(page.selectedModel(page.get()), "huge:local");

  go["model.find"] = () => [{ name: "only:cloud", cloud: true }];
  const requests = [];
  go["chat.send"] = (args) => requests.push(args);
  const picking = page.pickModel("only:local");
  await page.send("private", [photo]);
  assert.equal(await picking, false);
  assert.deepEqual(requests, []);
  assert.deepEqual(page.draftOf("a"), { text: "private", files: [photo] });
  assert.equal(await page.pickModel("only"), false);
  assert.equal(await page.pickModel("only:cloud"), true);
  // A remote alias can have the same name as a registry download.
  page.keep("models", { models: [{ name: "alias", cloud: true }] });
  go["model.find"] = () => [{ name: "alias", cloud: false }];
  assert.equal(await page.pickModel("alias"), false);
});

test("removing one model leaves its other names installed", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const deleted = [];
  const m = { name: "development", also: ["stable", "v1"], installed: true };
  go["model.delete"] = ({ model }) => deleted.push(model);
  go["model.here"] = () => [];
  const next = { name: "stable", installed: true };
  go["model.list"] = () => ({ models: [next] });
  page.keep("models", { models: [m, next] });
  const saved = [];
  go["prefs.set"] = ({ prefs }) => {
    saved.push(prefs.model);
    return { prefs };
  };
  await page.pickModel({ name: "development:local", installed: true });
  page.removeModel(m);
  t.mock.timers.tick(7000);
  await new Promise(setImmediate);
  assert.deepEqual(deleted, ["development"]);
  assert.deepEqual(saved, ["development:local", "stable"]);
  page.removeModel({ name: "stable" });
  await page.undo();
  t.mock.timers.tick(7000);
  assert.deepEqual(deleted, ["development"]);
});

test("Enter waits for the current search and ignores superseded results", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const id of ["yellow", "green"])
    ollama.event({ type: "chat.changed", chat: chat(id) });
  const pending = {};
  go["chat.search"] = ({ text }) =>
    new Promise((resolve) => (pending[text] = resolve));
  const begin = async (query) => {
    page.search(query);
    t.mock.timers.tick(120);
    await new Promise(setImmediate);
  };
  await begin("banana");
  pending.banana([{ id: "yellow", text: "banana yellow" }]);
  await new Promise(setImmediate);
  assert.equal(page.listed()[0].id, "yellow");

  page.search("banana green");
  assert.deepEqual(page.listed(), []);
  const enter = page.firstMatch();
  t.mock.timers.tick(120);
  await new Promise(setImmediate);
  pending["banana green"]([{ id: "green", text: "banana green" }]);
  assert.equal((await enter).id, "green");

  await begin("earlier");
  const stale = page.firstMatch();
  await begin("later");
  pending.later([]);
  pending.earlier([{ id: "yellow", text: "earlier" }]);
  assert.equal(await stale, undefined);
  assert.deepEqual(page.listed(), []);
  await begin("dismissed");
  const dismissed = page.firstMatch();
  page.search(null);
  pending.dismissed([{ id: "yellow", text: "dismissed" }]);
  assert.equal(await dismissed, undefined);
});

test("paste focuses the composer on Windows and Mac and prefers clipboard text", () => {
  assert.ok(files.pasteShortcut({ ctrlKey: true, key: "v" }));
  assert.ok(files.pasteShortcut({ metaKey: true, key: "v" }));
  assert.ok(!files.pasteShortcut({ ctrlKey: true, altKey: true, key: "v" }));
  const data = { files: [photo], getData: () => "some cells" };
  assert.deepEqual(files.pastedFiles(data), []);
  assert.deepEqual(files.pastedFiles({ ...data, getData: () => "" }), [photo]);
});

test("a drop reads every batch of a folder, skipping subfolders", async () => {
  const entry = (name) => ({
    isFile: true,
    file: (resolve) => resolve({ name }),
  });
  const folder = {
    isDirectory: true,
    createReader() {
      const batches = [
        [entry("one"), { isDirectory: true }],
        [entry("two")],
        [],
      ];
      return { readEntries: (resolve) => resolve(batches.shift()) };
    },
  };
  const items = [
    { kind: "file", webkitGetAsEntry: () => folder },
    { kind: "string" },
    { kind: "file", getAsFile: () => photo },
  ];
  const reading = files.droppedFiles({ items });
  items[2].getAsFile = () => null;
  assert.deepEqual(await reading, [{ name: "one" }, { name: "two" }, photo]);
  assert.deepEqual(await files.droppedFiles({ files: [photo] }), [photo]);
});

test("too many attachments warns and leaves the draft intact", async () => {
  const draft = { text: "keep me", files: [photo] };
  page.draft("a", draft);
  await page.addFiles(Promise.resolve(Array(10).fill(photo)));
  assert.match(page.get().toast, /up to 10 files/);
  assert.deepEqual(page.draftOf("a"), draft);
  await page.addFiles(Promise.resolve(Array(9).fill(photo)));
  assert.equal(page.draftOf("a").files.length, 10);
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

test("math leaves nested fences in a Markdown example alone", () => {
  const code = [
    "````md",
    "```js",
    'const pattern = "$x$";',
    "```",
    "````",
  ].join("\n");
  for (const live of [true, false]) {
    assert.equal(
      markup(code + "\n\nThen $y$.", live),
      code + "\n\nThen $$y$$.",
    );
  }
});

test("math resumes only after a matching fence on its own line", () => {
  for (const inner of ["```", "~~~js", "    ~~~"]) {
    const code = ["~~~md", inner, "$x$", "  ~~~~  "].join("\n");
    assert.equal(
      markup(code + "\nThen \\(y\\).", false),
      code + "\nThen $$y$$.",
    );
  }
});

test("a shorter fence cannot end a streaming example", () => {
  const code = "````md\n```\n$unfinished";
  assert.equal(markup(code, true), code);
  assert.equal(markup("Use `$x$` for $y$.", true), "Use `$x$` for $$y$$.");
});

test("math skips code in quotes, lists and indented blocks", () => {
  for (const code of [
    '> ```sh\n> echo "$HOME/${USER}"\n> ```',
    '- ```js\n  const pattern = "$x$";\n  ```',
    "    sed 's/\\(.*\\)/\\1/' file",
  ]) {
    for (const live of [true, false]) {
      assert.equal(
        markup(code + "\n\nThen $y$.", live),
        code + "\n\nThen $$y$$.",
      );
    }
  }
});

test("inline code can contain formulas, backticks and line breaks", () => {
  for (const code of ["``$x$``", "``a`b``", "`echo\n$x$`"]) {
    for (const live of [true, false]) {
      assert.equal(markup(code + " then $y$.", live), code + " then $$y$$.");
    }
  }
});

test("a streaming code span keeps its contents until the closing ticks arrive", () => {
  for (const ticks of ["`", "``"]) {
    for (const value of ["$x$", "[label](", "x ** 2", "echo\n$x$"]) {
      const start = "Use " + ticks;
      for (let i = 1; i <= value.length; i++) {
        const prefix = start + value.slice(0, i);
        assert.equal(markup(prefix, true), prefix + ticks);
      }
      const text = start + value + ticks;
      assert.equal(markup(text.slice(0, -1), true), text);
    }
  }
  const next = "Use `echo\n\nThen $y$.";
  assert.equal(markup(next, true), "Use `echo\n\nThen $$y$$.");
});

test("an interval keeps its opening bracket", () => {
  const text = "The interval is [0, 1).";
  assert.equal(markup(text, false), text);
  assert.equal(markup(text, true), text);
  assert.equal(markup("Open with [", false), "Open with [");
});

test("a link example in code cannot swallow the rest of the reply", () => {
  const text = "Type `[label](` then enter a URL.";
  for (const live of [true, false]) assert.equal(markup(text, live), text);
  assert.equal(markup("See [docs](https://exa", true), "See docs");
});

test("a nested fence keeps streaming code out of Markdown cleanup", () => {
  for (const intro of ["", "Example:\n\n"]) {
    const code = intro + "````md\n```py\nx ** 2";
    assert.equal(markup(code, true), code);
    assert.equal(markup(code + "\nvalues = [1", true), code + "\nvalues = [1");
    const closed = code + "\n```\n````\n\n";
    assert.equal(markup(closed + "**Next", true), closed + "**Next**");
  }
});

test("math can appear in a link label without changing its destination", () => {
  const url = "https://example.org/$file$/index";
  for (const live of [true, false]) {
    assert.equal(markup(`[See $x$](${url})`, live), `[See $$x$$](${url})`);
    for (const text of [url, `<${url}>`, `[docs][d]\n\n[d]: ${url}`]) {
      assert.equal(markup(text, live), text);
    }
  }
});

test("brackets and arguments in a formula stay together", () => {
  const link = "[docs](https://example.org/$file$/index)";
  for (const live of [false, true]) {
    for (const [source, tex] of [
      ["\\(\\mathcal{F}[f](\\xi)\\)", "\\mathcal{F}[f](\\xi)"],
      ["$T[f](x)$", "T[f](x)"],
      ["\\(E[X](t)\\)", "E[X](t)"],
      ["$T[f](x) + T[g](y)$", "T[f](x) + T[g](y)"],
    ]) {
      assert.equal(
        markup(source + " and " + link, live),
        "$$" + tex + "$$ and " + link,
      );
    }
    assert.equal(
      markup("\\(\\mathcal{F}[f](\\xi)\\)", live),
      "\n$$\n\\mathcal{F}[f](\\xi)\n$$\n",
    );
    assert.equal(markup("$T[f](x)$", live), "$$T[f](x)$$");
    const definition = "\n\n[x]: https://example.org/$file$";
    assert.equal(
      markup("$T[f][x]$" + definition, live),
      "$$T[f][x]$$" + definition,
    );
  }
  assert.equal(markup("Given $T[f](x)", true), "Given ");
});

test("opening a chat asks for nothing to be done in it", async () => {
  asked.length = 0;
  await page.openChat("b");
  assert.deepEqual(asked, ["chat.open"]);
});
