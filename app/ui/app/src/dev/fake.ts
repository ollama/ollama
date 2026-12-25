import type {
  AppState,
  Block,
  Changed,
  Event,
  Outgoing,
  Snapshot,
  Summary,
} from "../types";

// fake plays Go for `npm run dev` in a browser, so the page can be seen and
// changed without the app. The URL picks what shows:
//
//   /                    a new chat
//   /?chat               a chat with commands, changes and an approval
//   /?open=<id>          one of the sample chats, such as cart or d1, or
//                        reply, which has all a reply can have
//   /?onboarding         the first run (add &signedout to sign in)
//   /?page=settings      Settings, or ?page=apps for Apps
//   &model=glm-5.3:cloud starts with that model
//
// A message streams a reply. One with "build" in it runs a command that takes
// a while, one with "news" searches the web, one with "page" says something and
// then is quiet as it writes a file, and one with "table" starts with a table.

const now = Date.now();
const iso = (ms: number) => new Date(ms).toISOString();
const chat = (id: string, title: string, ago: number, more = {}): Summary => ({
  id,
  title,
  model: "gemma4:12b",
  local: true,
  folder: "/Users/alex/Projects/shop",
  branch: "fix/cart-total",
  started: iso(now - ago),
  updated: iso(now - ago),
  ...more,
});

// talk is a chat with one question and its answer.
const talk = (chat: Summary, ask: string, answer: string): Snapshot => ({
  chat,
  seq: 0,
  queued: [],
  blocks: [
    { id: "b1", kind: "user", time: Date.parse(chat.started), text: ask },
    { id: "b2", kind: "text", time: Date.parse(chat.started), text: answer },
    {
      id: "b3",
      kind: "end",
      time: Date.parse(chat.started),
      model: "gemma4:12b",
      local: true,
    },
  ],
});

const talks: Snapshot[] = [
  talk(
    chat("d1", "Summarize the Q3 report", 9e5, {
      status: "done",
      note: "Revenue grew 12%, led by the cloud plans.",
    }),
    "Summarize the Q3 report.",
    "Revenue grew **12%**, led by the cloud plans. Costs were flat, so most of it reached the bottom line.",
  ),
  talk(
    chat("h1", "Plan a trip to Lisbon", 864e5, { status: "done" }),
    "Plan three days in Lisbon for two of us.",
    "Three days, with a day trip to Sintra:\n\n1. Alfama and the castle, then dinner by the river\n2. Sintra, early, to be ahead of the crowds\n3. Belém in the morning, and the afternoon free",
  ),
  talk(
    chat("h2", "Rename photos by date", 3 * 864e5),
    "Rename the photos in this folder by the date they were taken.",
    "Done: 214 photos now start with their date. This is what I ran:\n\n```bash\nexiftool '-FileName<DateTimeOriginal' -d '%Y-%m-%d %H.%M.%S%%-c.%%e' .\n```",
  ),
  talk(
    chat("h3", "Clean up old downloads", 12 * 864e5),
    "Clean up old downloads.",
    "I moved 61 files to the Trash, which frees 8 GB.",
  ),
];

// every has everything a reply can have.
const every = talk(
  chat("reply", "Everything a reply can have", 6e4, { status: "done" }),
  "Show me every kind of thing you can write, all in one reply, please.\n\nEven what's rare.",
  `# A first heading

A paragraph with **bold**, *italic*, ~~struck~~, \`inline code\` and [a link](https://ollama.com). It runs on long enough to wrap onto a second line, so the space between lines shows.

## A second heading

1. A step
2. Another, with things under it:
   - One thing
   - Another, with \`code\`
3. The last

### A third heading

- [x] Done
- [ ] Not done yet

> A quote, which can run on for more than a line when what someone said was worth keeping whole.
> It has two lines.

\`\`\`python
import ollama

# Ask a model something.
def ask(question: str, model="gemma4:12b") -> str:
    reply = ollama.chat(model=model, messages=[{"role": "user", "content": question}])
    return reply["message"]["content"]  # a line long enough to run past the edge of the block
\`\`\`

| Model | Size | Context | What it's good at |
|:--|--:|--:|:--|
| Gemma 4 (12B) | 7.7 GB | 128K | Everyday questions |
| Qwen 4 | 36.7 GB | 256K | Code, and longer work |

---

averyveryveryverylongwordwithoutanyspacesthatcannotbreakanywhereunlessthepagebreaksitforus_and_a_path/that/is/long/too.txt

The end.`,
);

// What the cart chat's replies changed.
const edits: Changed[] = [
  {
    path: "src/cart/total.js",
    added: 4,
    removed: 2,
    patch: `--- a/src/cart/total.js
+++ b/src/cart/total.js
@@ -12,9 +12,11 @@
 export function total(items, coupon) {
   let sum = 0;
   for (const item of items) {
-    sum += item.price;
+    sum += item.price * item.quantity;
   }
-  return sum - coupon.amount;
+  // A coupon can't make the total less than nothing.
+  const off = coupon?.amount ?? 0;
+  return Math.max(0, sum - off);
 }
 
 export function count(items) {
`,
  },
  // As long as a page a model writes, so the panel has to scroll.
  {
    path: "src/cart/cart.html",
    added: 120,
    removed: 0,
    state: "new",
    patch:
      "--- a/src/cart/cart.html\n+++ b/src/cart/cart.html\n@@ -0,0 +1,120 @@\n" +
      Array.from(
        { length: 120 },
        (_, i) =>
          `+${" ".repeat((i % 4) * 4)}${i % 9 ? `<li class="item">Item ${i}</li>` : `<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />`}`,
      ).join("\n"),
  },
  {
    path: "src/cart/total.test.js",
    added: 7,
    removed: 0,
    state: "new",
    patch: `--- a/src/cart/total.test.js
+++ b/src/cart/total.test.js
@@ -0,0 +1,7 @@
+import { test, expect } from "vitest";
+import { total } from "./total";
+
+test("counts quantity", () => {
+  const items = [{ price: 5, quantity: 3 }];
+  expect(total(items)).toBe(15);
+});
`,
  },
];

// cart is a chat that changed files, and whose window is filling up.
const cart: Snapshot = {
  chat: chat("cart", "Fix the cart total", 72e5, {
    status: "done",
    note: "The total counts quantity now, and a missing coupon is fine.",
    changed: 2,
    context: { used: 18400, window: 32768, limit: 26214 },
  }),
  seq: 0,
  blocks: [
    {
      id: "b1",
      kind: "user",
      time: now - 26 * 36e5,
      text: "The cart total is wrong when there's more than one of something. Can you find out why?",
    },
    {
      id: "b2",
      kind: "tool",
      time: now - 26 * 36e5,
      name: "read",
      args: { path: "src/cart/total.js" },
      state: "done",
      output: "export function total(items, coupon) {…",
    },
    {
      id: "b3",
      kind: "text",
      time: now - 26 * 36e5,
      text: "`total` adds each item's price once and never looks at `quantity`, so three of something counts as one.\n\nThere's a second problem beside it: with no coupon, `coupon.amount` fails.\n\n1. Multiply the price by the quantity\n2. Treat a missing coupon as nothing off\n\nWant me to fix both?",
    },
    { id: "b4", kind: "end", time: now - 26 * 36e5, model: "gemma4:12b" },
    {
      id: "b5",
      kind: "notice",
      time: now - 72e5,
      state: "done",
      text: "Summarized earlier messages to make room",
      output:
        "The person found the cart total wrong for more than one of an item. `total` ignores `quantity` and fails with no coupon.",
    },
    {
      id: "b6",
      kind: "user",
      time: now - 72e5,
      text: "Yes, and add a test.",
    },
    {
      id: "b7",
      kind: "tool",
      time: now - 72e5,
      name: "edit",
      args: { path: "src/cart/total.js" },
      state: "done",
      output: "Updated src/cart/total.js (2 edits, 2 replacements).",
      patch: edits[0].patch,
    },
    {
      id: "b8",
      kind: "tool",
      time: now - 72e5,
      name: "write",
      args: { path: "src/cart/total.test.js" },
      state: "done",
      output: "Wrote 182 bytes to src/cart/total.test.js",
    },
    {
      id: "b9",
      kind: "tool",
      time: now - 72e5,
      name: "bash",
      args: { command: "npm test" },
      state: "done",
      output: "Test Files  1 passed (1)\n     Tests  1 passed (1)",
    },
    {
      id: "b9a",
      kind: "tool",
      time: now - 72e5,
      name: "bash",
      args: { command: "git diff src/cart/total.js" },
      state: "done",
      output:
        "diff --git a/src/cart/total.js b/src/cart/total.js\nindex 3f2a1c4..8b7e9d0 100644\n" +
        edits[0].patch,
    },
    {
      id: "b10",
      kind: "text",
      time: now - 71e5,
      text: "Both are fixed, and the new test passes. The total counts **quantity** now, and a missing coupon is fine.",
    },
    {
      id: "b11",
      kind: "end",
      time: now - 71e5,
      model: "gemma4:12b",
      changes: { files: edits.map(({ patch: _, ...f }) => f) },
    },
  ],
};

const sample: Snapshot = {
  chat: chat("sample", "Tidy up my projects", 6e5, {
    status: "waiting",
    note: "Run find ~/Projects -name .DS_Store -delete",
  }),
  seq: 0,
  blocks: [
    {
      id: "b1",
      kind: "user",
      time: now - 6e5,
      text: "Tidy up my projects: what's taking space, and remove the .DS_Store files.",
    },
    {
      id: "b2",
      kind: "tool",
      time: now - 6e5,
      name: "bash",
      args: { command: "du -sh ~/Projects/*/node_modules | sort -rh" },
      state: "done",
      output: "9.0G web/node_modules\n4.1G api/node_modules",
    },
    {
      id: "b3",
      kind: "tool",
      time: now - 6e5,
      name: "bash",
      args: { command: "find ~/Projects -name .DS_Store | wc -l" },
      state: "done",
      output: "42",
    },
    {
      id: "b4",
      kind: "text",
      time: now - 5e5,
      text: "`node_modules` folders take **38 GB** across 12 projects. The biggest is `web/node_modules`, at 9 GB.\n\nThere are **42** `.DS_Store` files. I'll remove them.",
    },
    {
      id: "b5",
      kind: "tool",
      time: now - 5e5,
      name: "bash",
      args: { command: "find ~/Projects -name .DS_Store -delete" },
      state: "waiting",
      always: "Always allow this command",
      review: {
        model: "deepseek-v4.1-flash:cloud",
        outcome: "unavailable",
        risk_level: "medium",
        rationale: "Deletes files across every project.",
      },
    },
  ],
};

const models = [
  {
    name: "gemma4:12b",
    label: "Gemma 4 12B",
    description: "Fast on this computer",
    cloud: false,
    installed: true,
    size: 8.1e9,
    recommended: true,
  },
  {
    name: "qwen3.6:27b",
    label: "Qwen 3.6 27B",
    description: "Stronger at code",
    cloud: false,
    installed: false,
    size: 17e9,
    recommended: true,
  },
  {
    name: "glm-5.3:cloud",
    label: "GLM 5.3",
    description: "In Ollama's cloud",
    cloud: true,
    installed: false,
    recommended: true,
  },
  {
    name: "llama3.2:3b",
    label: "llama3.2:3b",
    cloud: false,
    installed: true,
    size: 2e9,
  },
  {
    name: "kimi-k3.1-pro:cloud",
    label: "kimi-k3.1-pro",
    cloud: true,
    installed: false,
  },
  {
    name: "glm-5.4:cloud",
    label: "glm-5.4",
    cloud: true,
    installed: true,
  },
  {
    name: "qwen4",
    label: "qwen4",
    cloud: false,
    installed: false,
    size: 35.9e9,
  },
  ...[
    "glm-5.3-flash",
    "deepseek-v4.1-flash",
    "minimax-m3",
    "minimax-m3.1-flash",
    "mimo-v2.6-pro",
    "mimo-v2.6-flash",
    "inkling-2-small",
    "gemma4:31b",
    "mistral-large-4",
    "kimi-k3",
    "deepseek-v4.1-flash:1017",
    "mistral-5-nano",
  ].map((label) => ({
    name: label + (label.includes(":") ? "-cloud" : ":cloud"),
    label,
    cloud: true,
    installed: false,
  })),
];

const thought =
  "The person wants to know what's in Downloads. I should total the sizes, find the biggest files, and see what kinds of files take the most room. Installers are usually the easiest win.";

const reply =
  "Here's what I found in **Downloads**:\n\n- **42 GB** in all, across 318 files\n- The biggest is `installer.dmg`, at 12 GB\n- Most of the rest is old [Xcode](https://developer.apple.com/xcode/) betas\n\n| Kind | Size |\n|---|---|\n| Installers | 31 GB |\n| Videos | 8 GB |\n\nWant me to clear out the installers?";

// photo is a small picture of a beach at dusk, drawn, as a data URL.
function photo() {
  const c = document.createElement("canvas");
  c.width = 480;
  c.height = 320;
  const g = c.getContext("2d")!;
  const sky = g.createLinearGradient(0, 0, 0, 200);
  sky.addColorStop(0, "#f6a96b");
  sky.addColorStop(1, "#fbd9a6");
  g.fillStyle = sky;
  g.fillRect(0, 0, 480, 200);
  g.fillStyle = "#3f7fb5";
  g.fillRect(0, 200, 480, 50);
  g.fillStyle = "#e9d3a5";
  g.fillRect(0, 250, 480, 70);
  g.fillStyle = "#fff3c4";
  g.beginPath();
  g.arc(330, 190, 34, 0, Math.PI * 2);
  g.fill();
  return c.toDataURL("image/jpeg", 0.85);
}

export function fake(emit: (e: Event) => void) {
  const q = new URL(location.href).searchParams;
  let seq = 0;
  // Events and results are copies, as Go's JSON is.
  const event = (e: object) =>
    emit(structuredClone({ seq: ++seq, ...e }) as Event);
  // turns are the chats working, and before is each as it was before a
  // message in it was last changed.
  const turns = new Map<string, object>();
  const before = new Map<string, Pick<Snapshot, "blocks" | "chat">>();
  const chats = new Map<string, Snapshot>([
    ["sample", sample],
    ["cart", cart],
    ["reply", every],
    ...talks.map((t): [string, Snapshot] => [t.chat.id, t]),
  ]);
  // The first run has no chats, and none of the models it offers.
  if (q.has("onboarding")) {
    const [pick, , , ...rest] = models;
    const cloud = rest.filter((m) => /glm-5.3-flash|kimi|v4.1/.test(m.name));
    models.splice(0, models.length, pick, ...cloud);
    Object.assign(pick, {
      name: "qwen3.5:9b-q4_K_M",
      label: "qwen3.5:9b-q4_K_M",
      installed: false,
      size: 6.6e9,
    });
    for (const m of cloud) m.recommended = true;
  }
  const state: AppState = {
    user: { name: "Alex Rivera", firstName: "Alex", home: "/Users/alex" },
    prefs: {
      model:
        q.get("model") ??
        (q.has("onboarding") ? "qwen3.5:9b-q4_K_M" : "gemma4:12b"),
      effort: "medium",
      mode: "ask",
      webSearch: true,
      appearance: "",
      agent: q.has("agent"),
    },
    folder: "/Users/alex/Ollama",
    onboarding: q.has("onboarding"),
    page: (q.get("page") as AppState["page"]) ?? "",
    host: {
      folders: true,
      files: true,
      apps: true,
      updates: true,
      reveal: true,
    },
    update: false,
  };
  const settings = {
    cloud: true,
    expose: false,
    models: "/Users/alex/.ollama/models",
    contextLength: 0,
    defaultContextLength: 32768,
    autoUpdate: true,
  };

  const ops: Record<string, (a: Record<string, any>) => unknown> = {
    "app.state": () => state,
    "chat.list": () =>
      q.has("onboarding")
        ? []
        : [
            sample.chat,
            chat("w1", "Review the checkout code", 4e4, {
              status: "working",
              note: "Reading cart.js",
            }),
            cart.chat,
            ...talks.map((t) => t.chat),
          ],
    "chat.new": ({ incognito }) => {
      const empty = [...chats.values()].find(
        (c) => !c.blocks.length && c.chat.incognito === incognito,
      );
      if (empty) return empty.chat;
      const id = `new-${chats.size}`;
      chats.set(id, {
        chat: chat(id, "New chat", 0, {
          incognito,
          folder: state.folder,
          branch: undefined,
        }),
        blocks: [],
        seq: 0,
      });
      return chats.get(id)!.chat;
    },
    "chat.mark": (a) => {
      const c = chats.get(a.id)!;
      c.chat = {
        ...c.chat,
        pinned: !!a.pinned && !a.archived,
        archived: !!a.archived,
      };
      event({ type: "chat.changed", chat: c.chat });
    },
    "chat.delete": (a) => {
      chats.delete(a.id);
      event({ type: "chat.deleted", id: a.id });
    },
    "chat.restore": (a) => {
      const c = talks.find((t) => t.chat.id === a.id) ?? sample;
      chats.set(a.id, c);
      event({ type: "chat.changed", chat: c.chat });
    },
    "chat.skipWeb": () => null,
    "model.warm": () => null,
    "chat.usage": (a) => {
      const c = chats.get(a.id)?.chat.context;
      const cloud = /cloud$/.test(a.model);
      const window = cloud ? 262144 : 32768;
      return {
        used: c?.used ?? 0,
        window,
        limit: window * 0.8,
        ...(c && { system: 1650, tools: 2400 }),
      };
    },
    // A download takes a few seconds, and the model is here after.
    "model.pull": (a) => {
      const m = models.find((m) => m.name === a.model);
      const total = m?.size ?? 8e9;
      let completed = 0;
      const t = setInterval(() => {
        completed = Math.min(total, completed + total / 20);
        event({ type: "model.pull", model: a.model, completed, total });
        if (completed < total) return;
        clearInterval(t);
        if (m) m.installed = true;
        event({ type: "model.pull", model: a.model, done: true });
      }, 250);
    },
    "chat.open": (a) => {
      // The address can open one of the chats first.
      const first = q.has("chat") ? "sample" : q.get("open");
      q.delete("chat");
      q.delete("open");
      return { ...(chats.get(first ?? a.id) ?? sample), seq };
    },
    // A message sent while the chat works waits for the model's next
    // step, and one sent while a call waits declines it.
    "chat.send": (a) => {
      const c = chats.get(a.id)!;
      for (const b of c.blocks) {
        if (b.state !== "waiting") continue;
        b.state = "denied";
        event({ type: "chat.block", id: a.id, block: b });
      }
      if (turns.has(a.id)) {
        const item = { id: `q${++seq}`, text: a.text, files: a.files };
        c.queued = [...(c.queued ?? []), item];
        return event({ type: "chat.queued", id: a.id, queued: c.queued });
      }
      c.chat.edited = undefined;
      return void stream(c, a.text, a.files);
    },
    "chat.unqueue": (a) => {
      const c = chats.get(a.id)!;
      const all = c.queued ?? [];
      const back = all.filter((i) => !a.item || i.id === a.item);
      c.queued = all.filter((i) => !back.includes(i));
      event({ type: "chat.queued", id: a.id, queued: c.queued });
      return back;
    },
    "chat.stop": (a) => {
      const c = chats.get(a.id)!;
      const back = c.queued ?? [];
      c.queued = [];
      event({ type: "chat.queued", id: a.id, queued: [] });
      turns.delete(a.id);
      return back;
    },
    "chat.since": (a) => {
      const c = chats.get(a.id)!;
      const at = c.blocks.findIndex((b) => b.id === a.block);
      return c.blocks
        .slice(at)
        .flatMap((b) => (b.changes?.undone ? [] : (b.changes?.files ?? [])))
        .length;
    },
    "chat.edit": (a) => {
      const c = chats.get(a.id)!;
      turns.delete(a.id);
      const at = c.blocks.findIndex((b) => b.id === a.block);
      const files = c.blocks[at].files;
      before.set(a.id, { blocks: c.blocks, chat: c.chat });
      c.blocks = c.blocks.slice(0, at);
      event({ type: "chat.replaced", id: a.id, blocks: c.blocks });
      void stream(c, a.text, files);
      const edited = a.again ? undefined : c.blocks[at].id;
      c.chat = { ...c.chat, edited, changed: a.restore ? 0 : c.chat.changed };
      event({ type: "chat.changed", chat: c.chat });
      return { files: a.restore ? 2 : 0 };
    },
    "chat.unedit": (a) => {
      const c = chats.get(a.id)!;
      turns.delete(a.id);
      Object.assign(c, before.get(a.id));
      event({ type: "chat.replaced", id: a.id, blocks: c.blocks });
      event({ type: "chat.changed", chat: c.chat });
    },
    "chat.changes": (a) => {
      const c = chats.get(a.id)!;
      const reply = c.blocks.find((b) => b.id === a.block);
      const undone = reply?.changes?.undone;
      const repo = !a.block && /shop/.test(c.chat.folder ?? "");
      return { files: undone || c.chat.changed ? edits : [], undone, repo };
    },
    "chat.look": () => null,
    "command.stop": (a) => {
      for (const c of chats.values())
        for (const b of c.blocks)
          if (b.id === a.block && c.chat.id === a.id) {
            b.state = "stopped";
            event({ type: "chat.block", id: a.id, block: b });
          }
    },
    "command.background": (a) => {
      for (const c of chats.values())
        for (const b of c.blocks)
          if (b.id === a.block && c.chat.id === a.id) {
            b.away = true;
            event({ type: "chat.block", id: a.id, block: b });
          }
    },
    "chat.undo": (a) => {
      const c = chats.get(a.id)!;
      const b = c.blocks.find((b) => b.id === a.block)!;
      b.changes = { ...b.changes!, undone: !a.redo };
      event({ type: "chat.block", id: a.id, block: b });
      c.chat = { ...c.chat, changed: a.redo ? 2 : 0 };
      event({ type: "chat.changed", chat: c.chat });
      return { files: 2 };
    },
    "chat.folder": (a) => {
      const c = chats.get(a.id)!;
      const branch = /shop/.test(a.folder) ? "fix/cart-total" : undefined;
      c.chat = { ...c.chat, folder: a.folder, branch, worktree: false };
      event({ type: "chat.changed", chat: c.chat });
    },
    "chat.worktree": (a) => {
      const c = chats.get(a.id)!;
      c.chat = { ...c.chat, worktree: a.worktree };
      event({ type: "chat.changed", chat: c.chat });
    },
    "folder.reveal": () => null,
    // Choosing files gives a photo and a document, as Go says what they
    // are: the photo with a small copy of it.
    "files.pick": () => [
      {
        name: "beach.jpg",
        path: "/Users/alex/Pictures/beach.jpg",
        thumb: photo(),
      },
      { name: "Q3 report.pdf", path: "/Users/alex/Documents/Q3 report.pdf" },
    ],
    "chat.approve": (a) => {
      const c = chats.get(a.id) ?? sample;
      const b = c.blocks.find((b) => b.id === a.block);
      if (b) {
        b.state = a.allow ? "done" : "denied";
        event({ type: "chat.block", id: a.id, block: b });
      }
    },
    "prefs.set": (a) => Object.assign(state, { prefs: a.prefs }),
    "ollama.get": () => settings,
    "ollama.set": (a) => Object.assign(settings, a.ollama),
    "ollama.reset": () => Object.assign(settings, { contextLength: 0 }),
    "folder.pick": () => ({ path: "/Users/alex/Documents" }),
    "onboarding.finish": () => (state.onboarding = false),
    "model.list": () => ({ models }),
    "model.here": () =>
      models
        .filter((m) => m.installed)
        .sort((a, b) => (b.size ?? 0) - (a.size ?? 0)),
    "model.delete": (a) => {
      const m = models.find((m) => m.name === a.model);
      if (m) m.installed = false;
    },
    "model.find": async (a) => {
      await new Promise((r) => setTimeout(r, 300));
      const [, name = "", tag = ""] =
        /^(gemma4|qwen3\.5|qwen4|glm-5\.3)(?::([\w.-]+?))?(?:[:-]cloud)?$/.exec(
          a.text.trim(),
        ) ?? [];
      if (!name) return [];
      const base = name + (tag && tag !== "cloud" ? `:${tag}` : "");
      const size = tag.startsWith("9b") ? 6.6e9 : 20.4e9;
      const here = { name: base, label: base, cloud: false, size };
      const cloud = { name: `${base}-cloud`, label: base, cloud: true };
      return a.text.includes("cloud") ? [cloud, here] : [here, cloud];
    },
    "model.efforts": () => ({
      levels: ["off", "low", "medium", "high"],
      default: "medium",
      auto: !q.has("small"),
    }),
    "skills.list": () => [
      {
        name: "review",
        description: "Review a change for bugs before it lands",
      },
      {
        name: "release-notes",
        description: "Write release notes from commits",
      },
    ],
    "skills.import": () => "Imported 3 skills",
    "files.find": (a) =>
      [
        "cart.js",
        "cart.test.js",
        "package.json",
        "README.md",
        "src/",
        "src/checkout.js",
        "src/shopping-cart.ts",
        "src/total.js",
      ].filter((f) => f.toLowerCase().includes(a.text.toLowerCase())),
    "chat.compact": (a) => {
      const c = chats.get(a.id)!;
      const b: Block = {
        id: `n${++seq}`,
        kind: "notice",
        state: "running",
        text: "Summarizing earlier messages to make room",
      };
      c.blocks.push(b);
      event({ type: "chat.block", id: a.id, block: b });
      setTimeout(() => {
        b.state = "done";
        b.text = "Summarized earlier messages to make room";
        b.output = "The cart total was wrong, and is fixed.";
        event({ type: "chat.block", id: a.id, block: b });
      }, 1500);
    },
    "chat.search": (a) =>
      [...chats.values()].flatMap((c) => {
        const at = (b: Block) =>
          b.text?.toLowerCase().indexOf(a.text.toLowerCase()) ?? -1;
        const b = c.blocks.findLast((b) => at(b) >= 0 && b.kind !== "thinking");
        const text = b?.text?.slice(Math.max(0, at(b) - 40)).slice(0, 200);
        return text ? [{ id: c.chat.id, text }] : [];
      }),
    // Signed out, signing in is pretended by setting "signed-in" in
    // sessionStorage and focusing the window.
    account: () =>
      q.has("signedout") && !sessionStorage.getItem("signed-in")
        ? { signedIn: false, signinUrl: "https://ollama.com/connect" }
        : {
            signedIn: true,
            name: "alex",
            email: "alex@example.com",
            plan: "free",
            // &avatar=<url> gives the account a picture.
            avatar: q.get("avatar") ?? undefined,
          },
    "apps.list": () => ({
      connected: ["claude", "chatgpt"],
      launched: [
        {
          id: "claude",
          name: "Claude Code",
          description: "Anthropic's coding agent",
          installed: true,
          command: "ollama launch claude",
        },
        {
          id: "terminal",
          name: "Terminal",
          description: "Run local models from your terminal",
          installed: true,
          command: "ollama",
        },
      ],
    }),
    "apps.state": (a) =>
      a.app === "claude"
        ? {
            supported: true,
            installed: true,
            connected: false,
            used: false,
            configured: false,
            running: false,
            startFailed: false,
            portConflict: false,
            routedRequests: 0,
            autoMode: false,
          }
        : {
            status: {
              supported: true,
              installed: false,
              connected: false,
              used: false,
              running: false,
              maxModels: 3,
              requests: 0,
            },
            models: {
              settings: {
                supported: true,
                installed: false,
                connected: false,
                running: false,
                usesDefaults: true,
                selected: [],
                available: [],
                models: [],
                maxModels: 3,
              },
            },
          },
  };

  // stream plays a turn: the message, a moment's thought, a command, then a
  // reply written a few characters at a time, until it's stopped. What was
  // sent meanwhile is next.
  async function stream(s: Snapshot, text: string, files: Outgoing[] = []) {
    const id = s.chat.id;
    const turn = {};
    turns.set(id, turn);
    const on = () => turns.get(id) === turn;
    const wait = (ms: number) =>
      new Promise<void>((resolve) => setTimeout(() => on() && resolve(), ms));
    let next = s.blocks.length;
    const emitBlock = (block: Block) =>
      event({ type: "chat.block", id, block });
    const add = (b: Partial<Block>) => {
      const block = {
        ...b,
        id: `b${++next}-${++seq}`,
        time: Date.now(),
      } as Block;
      s.blocks.push(block);
      emitBlock(block);
      return block;
    };
    const status = (st: Summary["status"], note = "") => {
      s.chat = {
        ...s.chat,
        status: st,
        note,
        updated: iso(Date.now()),
        title: s.chat.title === "New chat" ? text.slice(0, 40) : s.chat.title,
      };
      event({ type: "chat.changed", chat: s.chat });
    };
    const end = (st: Summary["status"]) => {
      add({ kind: "end", model: state.prefs.model, local: true });
      status(st);
      turns.delete(id);
      const [q, ...rest] = s.queued ?? [];
      if (!q) return;
      s.queued = rest;
      void stream(s, q.text, q.files);
      event({ type: "chat.queued", id, queued: rest });
    };
    add({
      kind: "user",
      text,
      files: files.map((f) => ({
        name: f.name,
        path: f.path,
        thumb: f.data
          ? f.thumb && `data:image/png;base64,${f.data}`
          : f.path?.endsWith(".jpg")
            ? photo()
            : undefined,
      })),
    });
    status("working", "Loading Gemma 4 12B");
    // Stopping closes the reply as it is.
    const watch = setInterval(() => {
      if (on()) return;
      clearInterval(watch);
      if (turns.has(id) || !s.blocks.length) return;
      if (s.blocks.at(-1)!.kind !== "end" && s.chat.status === "working") {
        end("stopped");
      }
    }, 50);

    await wait(400);
    // A cloud model with no one signed in says so, as the server does.
    if (
      q.has("signedout") &&
      !sessionStorage.getItem("signed-in") &&
      /(:cloud|-cloud)$/.test(state.prefs.model)
    ) {
      add({
        kind: "error",
        text: "GLM 5.3 needs an Ollama account.",
        problem: {
          kind: "signin",
          title: "GLM 5.3 needs an Ollama account",
          detail:
            "An account is free. Ollama's cloud requires a plan or usage credits.",
          link: "Sign in",
        },
      });
      return end("failed");
    }
    if (/credit/i.test(text)) {
      if (!/cloud$/.test(state.prefs.model)) {
        add({
          kind: "tool",
          name: "web_search",
          args: { query: "tallest lighthouse" },
          state: "failed",
          output:
            "Error: Add usage credits to use web search, or subscribe and save up to 66%: https://ollama.com/plans",
          problem: {
            kind: "plan",
            title: "Web search requires a plan or usage credits",
            link: "See plans",
            url: "https://ollama.com/plans",
          },
        });
        add({
          kind: "text",
          text: "The tallest lighthouse is in Jeddah, at about **133 meters**. I couldn't search, so that may be out of date.",
        });
        return end("done");
      }
      add({
        kind: "error",
        text: "GLM 5.3 requires a plan or usage credits.",
        problem: {
          kind: "plan",
          title: "GLM 5.3 requires a plan or usage credits",
          link: "See plans",
          url: "https://ollama.com/plans",
        },
      });
      return end("failed");
    }
    if (/fail/i.test(text)) {
      add({ kind: "error", text: "model runner has unexpectedly stopped" });
      return end("failed");
    }
    if (/news|web/i.test(text)) {
      // It searches the web, then reads three pages at once.
      const w = add({
        kind: "tool",
        name: "web_search",
        args: { query: "news today" },
        state: "running",
      });
      await wait(700);
      w.state = "done";
      w.output = JSON.stringify([
        {
          title: "Top stories today",
          url: "https://apnews.com/hub/top-news",
          content: "…",
        },
        {
          title: "Breaking news, headlines and video",
          url: "https://www.cbsnews.com/",
          content: "…",
        },
      ]);
      emitBlock(w);
      for (const site of ["cbsnews.com", "apnews.com", "investing.com"]) {
        const f = add({
          kind: "tool",
          name: "web_fetch",
          args: { url: `https://${site}/` },
          state: "running",
        });
        await wait(400);
        f.state = site === "investing.com" ? "failed" : "done";
        f.output =
          f.state === "failed"
            ? "403 Forbidden"
            : JSON.stringify({ title: `${site} — Home`, content: "…" });
        emitBlock(f);
      }
    } else if (state.prefs.agent || !q.has("onboarding")) {
      const long = /build/i.test(text);
      const c = add({
        kind: "tool",
        name: "bash",
        args: {
          command: long
            ? "npm run build"
            : "du -sh ~/Downloads/* | sort -rh | head",
        },
        state: "running",
      });
      status("working", long ? "Running npm run build" : "Running du");
      if (long) {
        // A build prints as it goes.
        const printed = ["> shop@1.0.0 build", "> vite build", ""];
        for (let i = 1; i <= 24; i++) {
          printed.push(`✓ ${i * 37} modules transformed (src/part-${i}.js)`);
          event({
            type: "chat.output",
            id,
            block: c.id,
            output: printed.join("\n"),
          });
          await wait(250);
        }
        c.output = printed.join("\n") + "\n✓ built in 6.02s";
      } else {
        await wait(1500);
        c.output = "12G\tinstaller.dmg\n8.0G\tvideos\n4.1G\tXcode_beta.xip";
      }
      c.state = "done";
      emitBlock(c);
    }
    // What was sent while it worked is heard now, in the same turn.
    const heard = s.queued ?? [];
    if (heard.length) {
      add({ kind: "end", model: state.prefs.model, local: true });
      for (const m of heard)
        add({ kind: "user", text: m.text, files: m.files });
      s.queued = [];
      event({ type: "chat.queued", id, queued: [] });
    }
    // A model that thinks thinks next, for a couple of seconds.
    if (state.prefs.effort !== "off" && !q.has("onboarding")) {
      const t = add({ kind: "thinking", text: "" });
      for (let i = 0; i < thought.length; i += 12) {
        const delta = thought.slice(i, i + 12);
        t.text += delta;
        event({ type: "chat.text", id, block: t.id, delta });
        await wait(90);
      }
    }
    // A few characters at a time at uneven times, as a model's tokens come.
    const write = async (all: string) => {
      const b = add({ kind: "text", text: "" });
      for (let left = all; left;) {
        const n = 2 + Math.floor(Math.random() * 14);
        const delta = left.slice(0, n);
        left = left.slice(n);
        b.text += delta;
        event({ type: "chat.text", id, block: b.id, delta });
        await wait(20 + Math.random() * 160);
      }
    };
    if (/page/i.test(text)) {
      await write("I'll put it on a page.");
      await wait(5000);
      add({
        kind: "tool",
        name: "write",
        args: { path: "downloads.html" },
        state: "done",
        output: "Wrote 2,140 bytes to downloads.html",
      });
      await wait(400);
    }
    await write(
      /table/i.test(text)
        ? "| What's in Downloads | How much it takes | How many files there are |\n|---|---|---|\n| Installers | 31 GB | 12 |\n| Videos | 8 GB | 40 |\n\nWant me to clear out the installers?"
        : q.has("onboarding")
          ? "I can help with:\n\n- **Writing**, such as emails, notes and summaries\n- **Questions**, and explaining things step by step\n- **Code**, from a quick script to finding a bug\n\nWhat are you working on?"
          : reply,
    );
    s.chat.context = { used: 9200, window: 32768, limit: 26214 };
    end("done");
  }

  return async (op: string, args: object) => {
    await new Promise((r) => setTimeout(r, 50));
    if (op.startsWith("window.") || op === "page.log") return null;
    const f = ops[op];
    if (!f)
      throw new Error(`The fake can't ${op} yet: add it to src/dev/fake.ts`);
    return structuredClone((await f(args as Record<string, any>)) ?? null);
  };
}
