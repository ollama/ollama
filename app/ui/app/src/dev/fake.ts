import type { AppState, Block, Event, Snapshot, Summary } from "../types";

// fake plays Go for `npm run dev` in a browser, so the page can be seen and
// changed without the app. The URL picks what shows:
//
//   /                    a new chat
//   /?chat               a chat with commands, a reply and an approval
//   /?onboarding         the first run (add &signedout to sign in)
//   /?page=settings      Settings, or ?page=apps for Apps
//   &model=glm-5.3:cloud starts with that model
//
// Sending a message streams a reply.

const now = Date.now();
const iso = (ms: number) => new Date(ms).toISOString();
const chat = (id: string, title: string, ago: number, more = {}): Summary => ({
  id,
  title,
  model: "gemma4:12b",
  local: true,
  started: iso(now - ago),
  updated: iso(now - ago),
  ...more,
});

// main is the main chat, with a little said in it.
const main: Snapshot = {
  chat: chat("main", "Keeping the Desktop tidy", 3e6, { status: "done" }),
  seq: 0,
  blocks: [
    {
      id: "b1",
      kind: "user",
      time: now - 3e6,
      text: "What's a good way to keep my Desktop tidy?",
    },
    {
      id: "b2",
      kind: "text",
      time: now - 3e6,
      text: "Keep three folders on it: **Inbox**, **Working** and **Archive**. Once a week, move what's done to Archive.",
    },
    {
      id: "b3",
      kind: "end",
      time: now - 3e6,
      model: "gemma4:12b",
      local: true,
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
  const chats = new Map<string, Snapshot>([
    ["main", main],
    ["sample", sample],
  ]);
  const state: AppState = {
    user: { name: "Alex Rivera", firstName: "Alex" },
    prefs: {
      model: q.get("model") ?? "gemma4:12b",
      effort: "medium",
      mode: "ask",
      folder: "/Users/alex/Projects",
    },
    main: "main",
    onboarding: q.has("onboarding"),
    page: (q.get("page") as AppState["page"]) ?? "",
    host: { folders: true, files: true, apps: true, updates: true },
    update: false,
  };
  const ollama = {
    cloud: true,
    expose: false,
    models: "/Users/alex/.ollama/models",
    contextLength: 0,
    defaultContextLength: 32768,
    autoUpdate: true,
  };

  const ops: Record<string, (a: Record<string, any>) => unknown> = {
    "app.state": () => state,
    "chat.list": () => [
      main.chat,
      sample.chat,
      chat("w1", "Review the checkout code", 4e4, {
        status: "working",
        note: "Reading cart.js",
      }),
      chat("d1", "Summarize the Q3 report", 9e5, {
        status: "done",
        note: "Revenue grew 12%, led by the cloud plans.",
      }),
      chat("h1", "Plan a trip to Lisbon", 864e5, {
        status: "done",
        note: "Three days, with a day trip to Sintra.",
      }),
      chat("h2", "Rename photos by date", 3 * 864e5),
      chat("h3", "Clean up old downloads", 12 * 864e5),
    ],
    "chat.new": (a) => {
      const id = a?.incognito
        ? `ghost-${chats.size}`
        : q.has("chat")
          ? "sample"
          : `new-${chats.size}`;
      q.delete("chat");
      if (!chats.has(id))
        chats.set(id, {
          chat: chat(
            id,
            "New chat",
            0,
            a?.incognito ? { incognito: true } : {},
          ),
          blocks: [],
          seq: 0,
        });
      return chats.get(id)!.chat;
    },
    "chat.delete": (a) => {
      chats.delete(a.id);
      event({ type: "chat.deleted", id: a.id });
    },
    "chat.open": (a) => ({ ...(chats.get(a.id) ?? sample), seq }),
    // A message sent while a call waits takes over, as Go's Redirect does:
    // the call is declined, and the message goes.
    "chat.send": (a) => {
      const c = chats.get(a.id)!;
      for (const b of c.blocks) {
        if (b.state !== "waiting") continue;
        b.state = "denied";
        event({ type: "chat.block", id: a.id, block: b });
      }
      return stream(c, a.text, a.files);
    },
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
    "ollama.get": () => ollama,
    "ollama.set": (a) => Object.assign(ollama, a.ollama),
    "ollama.reset": () => ollama,
    "folder.pick": () => ({ path: "/Users/alex/Documents" }),
    "onboarding.finish": () => (state.onboarding = false),
    "model.list": () => ({ models, machine: "Apple M3", memory: 16 * 2 ** 30 }),
    "model.efforts": () => ({
      levels: ["off", "low", "medium", "high"],
      default: "medium",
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

  // stream plays a turn: the message, a moment's thought, then a reply
  // written a few words at a time.
  function stream(
    s: Snapshot,
    text: string,
    files: { name: string; path?: string; data?: string }[] = [],
  ) {
    const id = s.chat.id;
    const add = (b: Partial<Block>) => {
      const block = {
        ...b,
        id: `b${s.blocks.length + 1}`,
        time: Date.now(),
      } as Block;
      s.blocks.push(block);
      event({ type: "chat.block", id, block });
      return block;
    };
    const status = (st: Summary["status"]) => {
      s.chat = {
        ...s.chat,
        status: st,
        title: s.chat.title === "New chat" ? text.slice(0, 40) : s.chat.title,
      };
      event({ type: "chat.changed", chat: s.chat });
    };
    add({
      kind: "user",
      text,
      files: files.map((f) => ({
        name: f.name,
        path: f.path,
        thumb: f.data
          ? `data:image/png;base64,${f.data}`
          : f.path?.endsWith(".jpg")
            ? photo()
            : undefined,
      })),
    });
    status("working");
    // A cloud model with no one signed in says so, as the server does.
    if (
      q.has("signedout") &&
      !sessionStorage.getItem("signed-in") &&
      /(:cloud|-cloud)$/.test(state.prefs.model)
    ) {
      setTimeout(() => {
        add({
          kind: "error",
          text: "Sign in to use GLM 5.3.",
          problem: {
            kind: "signin",
            title: "Sign in to use GLM 5.3",
            detail: "GLM 5.3 runs in Ollama's cloud. An account is free.",
            link: "Sign in",
          },
        });
        add({ kind: "end", model: state.prefs.model });
        status("failed");
      }, 400);
      return;
    }
    // Asked for news, it searches the web, then reads three pages at once,
    // as a model with web search does.
    if (/news|web/i.test(text)) {
      setTimeout(() => {
        const w = add({
          kind: "tool",
          name: "web_search",
          args: { query: "news today" },
          state: "running",
        });
        setTimeout(() => {
          w.state = "done";
          // As the web search tool gives them.
          w.output = JSON.stringify([
            {
              title: "Top stories today",
              url: "https://apnews.com/hub/top-news",
              content: "…",
            },
            {
              title: "Stock market news and analysis",
              url: "https://www.investing.com/news/stock-market-news",
              content: "…",
            },
            {
              title: "Breaking news, headlines and video",
              url: "https://www.cbsnews.com/",
              content: "…",
            },
          ]);
          event({ type: "chat.block", id, block: w });
          ["cbsnews.com", "apnews.com", "investing.com"].forEach((site, i) => {
            const f = add({
              kind: "tool",
              name: "web_fetch",
              args: { url: `https://${site}/` },
              state: "running",
            });
            setTimeout(
              () => {
                f.state = i === 2 ? "failed" : "done";
                f.output =
                  i === 2
                    ? "403 Forbidden"
                    : JSON.stringify({ title: `${site} — Home`, content: "…" });
                event({ type: "chat.block", id, block: f });
              },
              500 + i * 300,
            );
          });
        }, 700);
      }, 300);
    } else
      // It runs a command first, for a second and a half.
      setTimeout(() => {
        const c = add({
          kind: "tool",
          name: "bash",
          args: { command: "du -sh ~/Downloads/* | sort -rh | head" },
          state: "running",
        });
        setTimeout(() => {
          c.state = "done";
          c.output = "12G\tinstaller.dmg\n8.0G\tvideos\n4.1G\tXcode_beta.xip";
          event({ type: "chat.block", id, block: c });
        }, 1500);
      }, 300);
    // A model that thinks thinks next, for a couple of seconds.
    const thinks = state.prefs.effort !== "off";
    if (thinks) {
      setTimeout(() => {
        const t = add({ kind: "thinking", text: "" });
        let left = thought;
        const tick = () => {
          if (!left) return;
          const delta = left.slice(0, 12);
          left = left.slice(12);
          t.text += delta;
          event({ type: "chat.text", id, block: t.id, delta });
          setTimeout(tick, 90);
        };
        tick();
      }, 2000);
    }
    setTimeout(
      () => {
        const b = add({ kind: "text", text: "" });
        // A few characters at a time at uneven times, as a model's tokens
        // come.
        let left = reply;
        const tick = () => {
          if (!left) {
            add({ kind: "end", model: state.prefs.model, local: true });
            return status("done");
          }
          const n = 2 + Math.floor(Math.random() * 14);
          const delta = left.slice(0, n);
          left = left.slice(n);
          b.text += delta;
          event({ type: "chat.text", id, block: b.id, delta });
          setTimeout(tick, 20 + Math.random() * 160);
        };
        tick();
      },
      thinks ? 4600 : 2100,
    );
  }

  return async (op: string, args: object) => {
    await new Promise((r) => setTimeout(r, 50));
    if (op.startsWith("window.") || op === "page.log" || op === "chat.stop")
      return null;
    const f = ops[op];
    if (!f)
      throw new Error(`The fake can't ${op} yet: add it to src/dev/fake.ts`);
    return structuredClone(f(args as Record<string, any>) ?? null);
  };
}
