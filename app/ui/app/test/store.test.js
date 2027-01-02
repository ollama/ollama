// Vite loads the page's store, and go plays Go.

import assert from "node:assert/strict";
import { after, beforeEach, mock, test } from "node:test";
import { loadPage } from "./page.js";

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

const vite = await loadPage(async ({ op, args }) => {
  asked.push(op);
  return go[op]?.(args) ?? null;
});
const page = await vite.ssrLoadModule("/src/store.ts");
const files = await vite.ssrLoadModule("/src/files.ts");
const { threadItems, stepSummary } =
  await vite.ssrLoadModule("/src/Blocks.tsx");

// Use one clock for the shared store so toast timers never outlive the tests.
mock.timers.enable({ apis: ["setTimeout"] });
after(() => mock.timers.reset());

const photo = { name: "photo.png", data: "AAAA" };
beforeEach(async () => {
  for (const id of ["a", "b"]) page.draft(id, { text: "", files: [] });
  await page.openChat("a");
});

test("thinking is shown by default and respects an explicit opt-out", async (t) => {
  assert.equal(page.get().thinking, true);
  t.mock.method(localStorage, "getItem", (key) =>
    key === "thinking" ? "hidden" : null,
  );
  const hidden = await vite.ssrLoadModule("/src/store.ts?hidden");
  assert.equal(hidden.get().thinking, false);
});

test("thinking durations use compact units and require both timestamps", async () => {
  const { elapsed } = await vite.ssrLoadModule("/src/ui.tsx");
  const start = 1000;
  assert.equal(elapsed(start, start + 240), "<1s");
  assert.equal(elapsed(start, start + 10_000), "10s");
  assert.equal(elapsed(start, start + 59_800), "1m");
  assert.equal(elapsed(start, start + 181_000), "3m1s");
  assert.equal(elapsed(start, start + 3_601_000), "1h1s");
  assert.equal(elapsed(start, undefined), "");
  assert.equal(elapsed(undefined, start), "");
  assert.equal(elapsed(start, start), "");
  assert.equal(elapsed(start, start - 1), "");
});

test("step groups add thinking time before rounding and exclude tool time", () => {
  const blocks = [
    { kind: "thinking", text: "First", time: 1000 },
    { kind: "tool", name: "bash", state: "done", time: 11_400 },
    { kind: "thinking", text: "Next", time: 40_000 },
    { kind: "tool", name: "powershell", state: "done", time: 210_400 },
    { kind: "text", text: "Done", time: 250_000 },
  ];
  const [group, reply] = threadItems(blocks, true, false);
  assert.deepEqual(
    group.steps.map((s) => s.block),
    blocks.slice(0, 4),
  );
  assert.equal(stepSummary(group.steps), "Thought for 3m1s, ran 2 commands");
  assert.equal(reply.at, 4);

  const [hidden] = threadItems(blocks, false, false);
  assert.deepEqual(
    hidden.steps.map((s) => s.block),
    [blocks[1], blocks[3]],
  );
  assert.equal(stepSummary(hidden.steps), "Ran 2 commands");
});

test("messages, replies and approvals stay outside step groups", () => {
  const call = { kind: "tool", name: "bash", state: "done" };
  for (const between of [
    { kind: "user", text: "One more thing" },
    { kind: "text", text: "I'll check" },
    { ...call, state: "waiting" },
    { kind: "end" },
  ]) {
    const items = threadItems([call, between, call], true, false);
    assert.deepEqual(
      items.map((i) => i.steps?.length),
      [1, undefined, 1],
    );
  }
});

test("a live thought finishes when the next block arrives", () => {
  const call = { kind: "tool", name: "read", state: "failed" };
  const thought = { kind: "thinking", time: 1000, text: "Checking" };
  const blocks = [call, thought];
  assert.equal(threadItems(blocks, true, true)[0].steps[1].live, true);
  assert.equal(threadItems(blocks, false, true)[0].steps.length, 1);
  assert.deepEqual(threadItems([thought], false, true), []);
  const done = (end) => threadItems([...blocks, end], true, true)[0].steps;
  const steps = done({ kind: "text", text: " ", time: 11_000 });
  assert.equal(steps[1].live, false);
  assert.equal(stepSummary(steps), "Couldn't read a file, thought for 10s");
  assert.equal(
    stepSummary(done({ kind: "end" })),
    "Couldn't read a file, thought",
  );
});

test("the sidebar shows the update banner three minor versions behind", () => {
  const prompt = (current, version) =>
    page.updatePrompt({ app: { update: { current, version } } });
  assert.equal(page.updatePrompt({ app: {} }), null);
  assert.equal(prompt("0.0.0", "0.40.8"), "button");
  assert.equal(prompt("0.40.8", ""), "button");
  assert.equal(prompt("0.40.8", "unknown"), "button");
  assert.equal(prompt("0.40.8", "0.40.99"), "button");
  assert.equal(prompt("0.40.26", "0.41.2"), "button");
  assert.equal(prompt("0.40.26", "0.42.99"), "button");
  assert.equal(prompt("0.40.26", "v0.43.0"), "banner");
  assert.equal(prompt("0.40.26-rc1", "0.44.1"), "banner");
  assert.equal(prompt("0.40.26", "0.39.99"), "button");
  assert.equal(prompt("0.40.26", "1.0.0"), "button");
});

test("dismissing an update keeps its button until a new release is ready", async (t) => {
  const update = { current: "0.40.1", version: "0.43.0" };
  go["app.state"] = () => ({ prefs: {}, update });
  t.after(() => delete go["app.state"]);
  const prompt = () => page.updatePrompt(page.get());
  await page.refreshState();
  assert.equal(prompt(), "banner");
  page.dismissUpdate();
  assert.equal(prompt(), "button");
  ollama.event({ type: "app.update", update });
  await page.refreshState();
  assert.equal(prompt(), "button");
  ollama.event({
    type: "app.update",
    update: { ...update, version: "0.44.0" },
  });
  assert.equal(prompt(), "banner");
});

test("switching between update controls cannot restart the app twice", async (t) => {
  const update = { current: "0.40.1", version: "0.46.0" };
  go["app.state"] = () => ({ prefs: {}, update });
  t.after(() => delete go["app.state"]);
  await page.refreshState();
  asked.length = 0;
  page.restartToUpdate();
  page.dismissUpdate();
  page.restartToUpdate();
  assert.equal(page.get().restarting, true);
  mock.timers.tick(50);
  await new Promise(setImmediate);
  assert.deepEqual(asked, ["app.update"]);
  mock.timers.tick(60_000);
  assert.equal(page.get().restarting, false);
});

test("startup saves only the login item and checks the OS accepted it", async (t) => {
  t.after(() => delete go["startup.set"]);
  const changes = [];
  go["startup.set"] = ({ enabled }) => {
    changes.push(enabled);
    return { enabled: false, locked: enabled };
  };
  const from = asked.length;
  assert.equal(await page.setStartAtLogin(false), true);
  assert.equal(await page.setStartAtLogin(true), false);
  assert.deepEqual(changes, [false, true]);
  assert.deepEqual(asked.slice(from), ["startup.set", "startup.set"]);
});

test("reset checks startup again after a pending read", async (t) => {
  t.after(() => {
    delete go["startup.get"];
    delete go["ollama.reset"];
  });
  let finish;
  go["startup.get"] = () => new Promise((resolve) => (finish = resolve));
  go["ollama.reset"] = () => {
    go["startup.get"] = () => ({ enabled: true });
    return {};
  };
  const from = asked.length;
  const stale = page.refresh("startup");
  const reset = page.setOllama("reset");
  await new Promise((resolve) => setImmediate(resolve));
  finish({ enabled: false });
  await Promise.all([stale, reset]);
  assert.deepEqual(asked.slice(from), [
    "startup.get",
    "ollama.reset",
    "startup.get",
  ]);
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

test("a late New Chat reply leaves a newer incognito chat alone", async (t) => {
  const create = go["chat.new"];
  t.after(() => (go["chat.new"] = create));
  let finish;
  go["chat.new"] = ({ incognito }) =>
    incognito
      ? chat("ghost next")
      : new Promise((resolve) => (finish = () => resolve(chat("late"))));

  const earlier = page.newChat();
  await page.newIncognito();
  page.draft("ghost next", { text: "unsent" });
  const calls = asked.length;
  finish();
  await earlier;
  assert.equal(page.get().open.chat.id, "ghost next");
  assert.equal(page.draftOf("ghost next").text, "unsent");
  assert.ok(!asked.slice(calls).includes("chat.delete"));
});

test("a chat picked while New Incognito is pending stays open", async (t) => {
  const create = go["chat.new"];
  t.after(() => (go["chat.new"] = create));
  let finish;
  go["chat.new"] = () =>
    new Promise((resolve) => (finish = () => resolve(chat("ghost late"))));

  const earlier = page.newIncognito();
  await page.openChat("b");
  finish();
  await earlier;
  assert.equal(page.get().open.chat.id, "b");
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

  // If another chat is picked while Auto is being saved, don't reset
  // the empty chat to Ask at all.
  const again = page.setMode("auto");
  const pending = page.newChat();
  await page.openChat("other");
  finish();
  await Promise.all([again, pending]);
  assert.deepEqual(operations, ["auto", "new", "auto"]);
  assert.equal(page.get().open.chat.id, "other");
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

test("a follow-up keeps the message being edited and its reply", () => {
  const first = { id: "first", kind: "user", text: "Hello" };
  const reply = { id: "reply", kind: "text", text: "Hi" };
  const next = { id: "next", kind: "user", text: "One more thing" };
  ollama.event({ type: "chat.block", id: "a", seq: 1, block: first });
  ollama.event({ type: "chat.block", id: "a", seq: 2, block: reply });
  page.startEditing(first.id);
  ollama.event({ type: "chat.block", id: "a", seq: 3, block: next });

  assert.deepEqual(page.get().open.blocks, [first, reply, next]);
  assert.equal(page.get().editing, first.id);
  assert.equal(page.landed.has("a:next"), false);
});

test("an edit can finish before its replacement arrives", async () => {
  const first = { id: "first", kind: "user", text: "Hello" };
  const revised = { id: "revised", kind: "user", text: "Hello again" };
  ollama.event({ type: "chat.block", id: "a", seq: 1, block: first });
  page.startEditing(first.id);
  assert.equal(await page.editMessage(first.id, revised.text), true);
  ollama.event({ type: "chat.replaced", id: "a", seq: 2, blocks: [] });
  assert.deepEqual(page.get().open.blocks, [first]);
  assert.equal(page.get().editing, first.id);

  ollama.event({ type: "chat.block", id: "a", seq: 3, block: revised });
  assert.deepEqual(page.get().open.blocks, [revised]);
  assert.equal(page.get().editing, null);
  assert.equal(page.landed.has("a:revised"), true);
});

test("replacing a message closes an editor removed with the rest of the chat", async (t) => {
  const first = { id: "first", kind: "user", text: "Hello" };
  const later = { id: "later", kind: "user", text: "One more thing" };
  const revised = { id: "new", kind: "user", text: "Hello again" };
  ollama.event({ type: "chat.block", id: "a", seq: 1, block: first });
  ollama.event({ type: "chat.block", id: "a", seq: 2, block: later });
  page.startEditing(first.id);
  let finish;
  go["chat.edit"] = () => new Promise((resolve) => (finish = resolve));
  t.after(() => delete go["chat.edit"]);
  const saved = page.editMessage(first.id, revised.text);
  await new Promise(setImmediate);

  page.startEditing(later.id);
  ollama.event({ type: "chat.replaced", id: "a", seq: 3, blocks: [] });
  ollama.event({ type: "chat.block", id: "a", seq: 4, block: revised });
  assert.deepEqual(page.get().open.blocks, [revised]);
  assert.equal(page.get().editing, null);
  finish();
  await saved;
  assert.equal(page.get().editing, null);
});

test("a retry skips the message being edited until the edit is canceled", async (t) => {
  const first = { id: "first", kind: "user", text: "Hello" };
  ollama.event({ type: "chat.block", id: "a", seq: 1, block: first });
  const sent = [];
  go["chat.edit"] = ({ text }) => sent.push(text);
  t.after(() => delete go["chat.edit"]);

  page.startEditing(first.id);
  page.again(first.id);
  await new Promise(setImmediate);
  assert.deepEqual(sent, []);
  assert.equal(page.get().editing, first.id);

  page.startEditing(null);
  page.again(first.id);
  await new Promise(setImmediate);
  assert.deepEqual(sent, [first.text]);
});

test("retrying a later message leaves an earlier edit open", async (t) => {
  const first = { id: "first", kind: "user", text: "Hello" };
  const later = { id: "later", kind: "user", text: "One more thing" };
  const retry = { ...later, id: "retry" };
  ollama.event({ type: "chat.block", id: "a", seq: 1, block: first });
  ollama.event({ type: "chat.block", id: "a", seq: 2, block: later });
  page.startEditing(first.id);
  go["chat.edit"] = () => {
    ollama.event({ type: "chat.replaced", id: "a", seq: 3, blocks: [first] });
    ollama.event({ type: "chat.block", id: "a", seq: 4, block: retry });
  };
  t.after(() => delete go["chat.edit"]);

  page.again(later.id);
  await new Promise(setImmediate);
  assert.deepEqual(page.get().open.blocks, [first, retry]);
  assert.equal(page.get().editing, first.id);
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

test("removing one model leaves its other names installed", async () => {
  const deleted = [];
  const m = { name: "development", also: ["stable", "v1"], installed: true };
  go["model.delete"] = ({ model }) => deleted.push(model);
  go["model.here"] = () => [];
  const next = { name: "stable", installed: true };
  go["model.list"] = () => ({ models: [next] });
  page.keep("models", { models: [m, next] });
  const saved = [];
  go["app.state"] = () => ({ prefs: { model: saved.at(-1) ?? "stable" } });
  await page.refreshState();
  go["prefs.set"] = ({ prefs }) => {
    saved.push(prefs.model);
    return { prefs };
  };
  await page.pickModel({ name: "development:local", installed: true });
  page.removeModel(m);
  mock.timers.tick(7000);
  await new Promise(setImmediate);
  assert.deepEqual(deleted, ["development"]);
  assert.deepEqual(saved, ["development:local", "stable"]);
  const sent = [];
  go["chat.send"] = ({ model }) => sent.push(model);
  await page.send("continue");
  assert.deepEqual(sent, ["stable"]);
  page.removeModel({ name: "stable" });
  await page.undo();
  mock.timers.tick(7000);
  assert.deepEqual(deleted, ["development"]);
});

test("removing the default model respects other picks", async () => {
  const old = { name: "old", installed: true };
  const next = { name: "next", installed: true };
  const choice = { name: "choice", installed: true };
  const backup = { name: "backup", installed: true };
  let prefs = { model: old.name };
  const saving = Promise.withResolvers();
  go["app.state"] = () => ({ prefs });
  go["prefs.set"] = async (args) => {
    if (args.prefs.model === choice.name) await saving.promise;
    prefs = args.prefs;
    return { prefs };
  };
  let models = [old, next, backup, choice];
  go["model.delete"] = ({ model }) => {
    models = models.filter((m) => m.name !== model);
  };
  go["model.here"] = () => models;
  go["model.list"] = () => ({ models });
  page.keep("models", { models });
  await page.refreshState();
  await page.openChat("different");
  page.removeModel(old);
  mock.timers.tick(7000);
  await new Promise(setImmediate);
  assert.equal(page.get().app.prefs.model, "next");
  assert.equal(page.selectedModel(page.get()), "local");

  // A pick made during Undo can still be saving when the timer runs out.
  await page.pickModel(next);
  page.removeModel(next);
  const picked = page.pickModel(choice);
  mock.timers.tick(7000);
  await new Promise(setImmediate);
  saving.resolve();
  await picked;
  await new Promise(setImmediate);
  assert.equal(page.selectedModel(page.get()), "choice");
  assert.equal(page.get().app.prefs.model, "choice");
});

test("Enter waits for the current search and ignores superseded results", async () => {
  for (const id of ["yellow", "green"])
    ollama.event({ type: "chat.changed", chat: chat(id) });
  const pending = {};
  go["chat.search"] = ({ text }) =>
    new Promise((resolve) => (pending[text] = resolve));
  const begin = async (query) => {
    page.search(query);
    mock.timers.tick(120);
    await new Promise(setImmediate);
  };
  await begin("banana");
  pending.banana([{ id: "yellow", text: "banana yellow" }]);
  await new Promise(setImmediate);
  assert.equal(page.listed()[0].id, "yellow");

  page.search("banana green");
  assert.deepEqual(page.listed(), []);
  const enter = page.firstMatch();
  mock.timers.tick(120);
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

test("a draft can't be sent until all its attachments are ready", async (t) => {
  const sent = [];
  go["chat.send"] = ({ text, files }) =>
    sent.push([text, files.map((f) => f.name)]);
  t.after(() => delete go["chat.send"]);
  page.draft("a", { text: "Summarize" });
  let read;
  const added = page.addFiles(new Promise((r) => (read = r)));
  assert.equal(page.sendDraft("a", "Summarize"), false);
  await page.addFiles(Promise.resolve([photo]));
  assert.equal(page.sendDraft("a", "Summarize"), false);
  assert.deepEqual(page.draftOf("a"), { text: "Summarize", files: [photo] });

  read([{ name: "notes.txt", data: "AAAA" }]);
  await added;
  assert.deepEqual(sent, []);
  assert.equal(page.sendDraft("a", "Summarize"), true);
  page.draft("a", { text: "Next" });
  assert.equal(page.sendDraft("a", "Next"), true);
  await new Promise(setImmediate);
  assert.deepEqual(sent, [
    ["Summarize", ["photo.png", "notes.txt"]],
    ["Next", []],
  ]);
});

test("a failed file read leaves the draft available to send", async () => {
  page.draft("a", { text: "Keep me", files: [photo] });
  await page.addFiles(Promise.reject(new Error("couldn't read the file")));
  assert.deepEqual(page.draftOf("a"), { text: "Keep me", files: [photo] });
  assert.equal(page.sendDraft("a", "Keep me"), true);
  await new Promise(setImmediate);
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

test("a deletion is final only when its Undo offer ends", async () => {
  const forgotten = [];
  go["chat.forget"] = ({ id }) => forgotten.push(id);
  await page.remove("a");
  await page.undo();
  mock.timers.tick(7000);
  assert.deepEqual(forgotten, []);

  await page.remove("a");
  assert.deepEqual(forgotten, []);
  await page.remove("b");
  await new Promise(setImmediate);
  assert.deepEqual(forgotten, ["a"]);
  mock.timers.tick(7000);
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
