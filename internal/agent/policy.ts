import { CustomEditor, ThinkingSelectorComponent, isToolCallEventType, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { getSupportedThinkingLevels } from "@earendil-works/pi-ai";
import { runCommands } from "./run-commands.ts";
import { inCloud, localAllocationCheck, reviewAction, reviewerFor, reviewers, approvalStatus } from "./auto-review.ts";
import { readResultText, shortenToolText, type ReadTruncation } from "./tool-output.ts";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";
import { readFile, realpath, stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

// Resolve shorthand once so the approval and the tool see the same path.
function toolPath(cwd: string, value: string): string {
  const path = value.replace(/^@/, "").replace(/[\u00a0\u2000-\u200a\u202f\u205f\u3000]/g, " ");
  if (path.startsWith("file://")) return fileURLToPath(path);
  if (path === "~") return homedir();
  if (path.startsWith("~/") || path.startsWith("~" + sep)) return resolve(homedir(), path.slice(2));
  return resolve(cwd, path);
}

// A write can create missing directories. Resolve the nearest existing parent
// before checking that its destination is in the user's working folder.
async function fileTarget(path: string): Promise<string> {
  try { return await realpath(path); }
  catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT" || dirname(path) === path) throw err;
    return join(await fileTarget(dirname(path)), basename(path));
  }
}

async function inFolder(cwd: string, target: string) {
  const path = relative(await realpath(cwd), target);
  return !isAbsolute(path) && path !== ".." && !path.startsWith(".." + sep);
}

function changes(previous: string, next: string): string {
  const before = previous.split("\n"), after = next.split("\n");
  let first = 0, lastBefore = before.length, lastAfter = after.length;
  while (first < lastBefore && first < lastAfter && before[first] === after[first]) first++;
  while (lastBefore > first && lastAfter > first && before[lastBefore-1] === after[lastAfter-1]) {
    lastBefore--;
    lastAfter--;
  }
  return [
    ...before.slice(first, lastBefore).map(line => "- " + line),
    ...after.slice(first, lastAfter).map(line => "+ " + line),
  ].join("\n");
}

type SessionModel = NonNullable<ExtensionContext["model"]>;

const loginCommand = /^\s*\/login(?:\s|$)/;
const signinHint = "Run ollama signin in your terminal to sign in.";

function configureOllamaEditor(ctx: ExtensionContext, historyEnabled: () => boolean) {
  ctx.ui.addAutocompleteProvider(base => ({
    triggerCharacters: base.triggerCharacters,
    applyCompletion: base.applyCompletion.bind(base),
    shouldTriggerFileCompletion: base.shouldTriggerFileCompletion?.bind(base),
    async getSuggestions(lines, row, col, options) {
      if (loginCommand.test(lines[row].slice(0, col))) return null;
      const result = await base.getSuggestions(lines, row, col, options);
      if (!result || options.force || !/^\/\S*$/.test(result.prefix)) return result;
      const items = result.items.filter(item => item.value !== "login");
      return items.length ? {...result, items} : null;
    },
  }));

  let editor!: CustomEditor;
  let getFocusedComponent: (() => unknown) | undefined;
  ctx.ui.setEditorComponent((tui, theme, keybindings) => {
    editor = new CustomEditor(tui, theme, keybindings, {embedWorkingStatus: true});
    const addToHistory = editor.addToHistory.bind(editor);
    editor.addToHistory = text => { if (historyEnabled()) addToHistory(text); };
    if ("getFocusedComponent" in tui && typeof tui.getFocusedComponent === "function") {
      getFocusedComponent = tui.getFocusedComponent.bind(tui);
    }
    return editor;
  });
  const submit = editor.onSubmit;
  editor.onSubmit = text => {
    if (/^(?:\/set system\s+)?"""/.test(text)) {
      const start = text.indexOf('"""') + 3;
      if (!text.slice(start).endsWith('"""')) {
        editor.setText(text + "\n");
        return;
      }
      if (text.startsWith('"""')) text = text.slice(start, -3);
    }
    if (loginCommand.test(text)) {
      ctx.ui.notify(signinHint, "info");
      return;
    }
    submit?.(text);
    if (text.trim() !== "/thinking" || !ctx.model) return;
    const picker = getFocusedComponent?.();
    if (!(picker instanceof ThinkingSelectorComponent)) return;

    const list = picker.getSelectList();
    const selected = list.getSelectedItem();
    let selectedIndex = 0;
    getSupportedThinkingLevels(ctx.model).forEach((_, index) => {
      list.setSelectedIndex(index);
      const item = list.getSelectedItem();
      if (item === selected) selectedIndex = index;
      if (item?.description) item.description = item.description.replace(/ \(~\d+k tokens\)/, "");
    });
    list.setSelectedIndex(selectedIndex);
  };
}

async function serverInfo(endpoint: string, body: object) {
  const response = await fetch(new URL(endpoint, process.env.OLLAMA_HOST), {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
    signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status} for ${endpoint}.`);
  return response.json();
}

export default function (agent: ExtensionAPI) {
  const toolsOff = process.env.OLLAMA_RUN_PERMISSION === "off";
  const toolModels = new Map<string, boolean>();
  if (process.env.OLLAMA_TASK_MODEL) toolModels.set(process.env.OLLAMA_TASK_MODEL, process.env.OLLAMA_RUN_MODEL_TOOLS === "true");
  function canUseTools(ctx: ExtensionContext) {
    return !toolsOff && ctx.model?.provider === "ollama" && toolModels.get(ctx.model.id) === true;
  }
  const run = runCommands(agent, canUseTools, async ctx => {
    updateTools(ctx);
    if (ctx.mode === "tui") await activeReviewer(ctx);
  });
  const folderTools = ["read", "edit", "write", "bash"];
  let webTools = process.env.OLLAMA_TASK_WEB === "1" ? ["ollama_cloud_web_search"] : [];
  agent.events.on("ollama:web-tools", tools => { webTools = tools as string[]; });
  function updateTools(ctx: ExtensionContext) {
    const tools = canUseTools(ctx) && !run.format ? [...folderTools, ...webTools] : [];
    agent.setActiveTools(tools);
    return tools.every(name => agent.getActiveTools().includes(name));
  }
  agent.events.on("ollama:model-capabilities", data => {
    const {id, capabilities} = data as {id: string; capabilities?: string[]};
    if (capabilities) toolModels.set(id, capabilities.includes("tools"));
  });
  async function selectTools(ctx: ExtensionContext) {
    const id = ctx.model?.id;
    if (process.env.OLLAMA_RUN_STATIC_REGISTRY === "true" && id && !toolModels.has(id)) {
      try {
        const info = await serverInfo("/api/show", {model: id});
        toolModels.set(id, info.capabilities?.includes("tools") === true);
      } catch {}
    }
    return updateTools(ctx);
  }
  const cloudEnabled = process.env.OLLAMA_TASK_NO_CLOUD !== "1";
  const modes = ["ask", "auto", "full"] as const;
  type PermissionMode = typeof modes[number];
  const requested = process.env.OLLAMA_RUN_PERMISSION;
  let mode: PermissionMode = requested === "ask" || requested === "auto" || requested === "full"
    ? requested : "ask";
  let cloudOverride = process.env.OLLAMA_TASK_REVIEW_MODEL || undefined;
  let checkAllocation: ReturnType<typeof localAllocationCheck> | undefined;
  let task = "";
  const denied = new Map<string, string>();
  const recent = new Map<boolean, string>();
  let switching = false;

  agent.on("before_agent_start", (event) => {
    denied.clear();
    task = event.messageType === "user" ? event.prompt : "";
  });
  agent.on("message_start", ({message}) => {
    if (message.role === "user") {
      task = typeof message.content === "string" ? message.content :
        message.content.flatMap(part => part.type === "text" ? [part.text] : []).join("\n");
    }
  });
  function rememberReviewSettings() {
    process.env.OLLAMA_RUN_PERMISSION = mode;
    process.env.OLLAMA_TASK_REVIEW_MODEL = cloudOverride ?? "";
  }

  let statusRevision = 0;
  async function activeReviewer(ctx: ExtensionContext) {
    const revision = ++statusRevision;
    const selected = canUseTools(ctx) && !run.format ? mode : "off";
    let reviewer: string | undefined;
    if (selected === "auto") {
      checkAllocation ??= localAllocationCheck();
      reviewer = await reviewerFor(ctx.model, cloudOverride, cloudEnabled, ctx.signal, checkAllocation);
    }
    // A slow allocation lookup must not repaint an older model or permission mode.
    if (ctx.mode === "tui" && revision === statusRevision) {
      ctx.ui.setStatus("ollama.cli.auto-review", approvalStatus(selected, Boolean(reviewer)));
    }
    return reviewer;
  }

  const reviewUsage = "/reviewer ask | auto | full | model <name>";
  agent.registerShortcut("shift+tab", {
    description: "Cycle tool approval (ask, auto, full)",
    handler: async ctx => {
      if (ctx.mode !== "tui") return;
      if (!ctx.isIdle()) return ctx.ui.notify("Change approval mode after this turn finishes.", "info");
      if (!canUseTools(ctx) || run.format) return ctx.ui.notify("Tools are off for this chat.", "info");
      mode = modes[(modes.indexOf(mode) + 1) % modes.length];
      rememberReviewSettings();
      await activeReviewer(ctx);
    },
  });
  agent.registerCommand("reviewer", {
    description: "Show or change tool review (" + reviewUsage + ")",
    getArgumentCompletions(prefix) {
      const options = [...modes, "on", "off", "model", "model default", ...reviewers.map(option => "model " + option.id)];
      return options.filter(value => value.startsWith(prefix)).map(value => ({value, label: value}));
    },
    async handler(args, ctx) {
      await ctx.waitForIdle();
      if (toolsOff) return ctx.ui.notify("Tools are off for this run.", "info");
      const [command, name, ...extra] = args.trim().split(/\s+/);
      if (command === "model" && !extra.length) {
        const value = name || (ctx.mode === "tui" && await ctx.ui.select("Reviewer", ["default", ...reviewers.map(option => option.label)]));
        if (!value) {
          if (ctx.mode !== "tui") ctx.ui.notify(reviewUsage, "info");
          return;
        }
        if (value === "default") {
          cloudOverride = undefined;
        } else {
          const option = reviewers.find(option => option.label === value || option.id === value);
          if (!option) return ctx.ui.notify("Choose default or " + reviewers.map(option => option.id).join(", ") + ".", "error");
          if (!cloudEnabled) return ctx.ui.notify("Ollama Cloud is disabled.", "error");
          cloudOverride = option.id;
        }
      } else if (!name && (command === "on" || command === "off")) {
        mode = command === "on" ? "auto" : "ask";
      } else if (!name && (command === "ask" || command === "auto" || command === "full")) {
        mode = command;
      } else if (command) {
        return ctx.ui.notify(reviewUsage, "error");
      }

      if (command) rememberReviewSettings();
      checkAllocation = undefined;
      const reviewer = await activeReviewer(ctx);
      if (!canUseTools(ctx) || run.format) {
        return ctx.ui.notify("Tools are off for this chat.", "info");
      }
      let status = mode === "full" ? "Full access. Tool calls run without review." : "Manual tool approval enabled.";
      if (reviewer) {
        const where = reviewer.endsWith(":local") ? " on your Ollama server" : " on Ollama Cloud";
        status = "Tool review sends your request and pending tool arguments to " + reviewer + where + ".";
      } else if (mode === "auto") {
        status = !cloudEnabled && (cloudOverride || (ctx.model && inCloud(ctx.model))) ? "Auto is selected. Asking for approval because Ollama Cloud is disabled." :
          "Auto is selected. Asking for approval because local review requires a confirmed allocation of at least 128k tokens.";
      }
      ctx.ui.notify(command ? status : status + " " + reviewUsage, "info");
    },
  });

  function rememberModel(ctx: ExtensionContext) {
    if (ctx.mode !== "tui" || ctx.model?.provider !== "ollama") return;
    const cloud = inCloud(ctx.model);
    recent.set(cloud, ctx.model.id);
  }

  agent.on("session_start", async (event, ctx) => {
    checkAllocation = undefined;
    if (ctx.mode === "tui" && event.reason === "startup" && ctx.model?.id !== process.env.OLLAMA_TASK_MODEL) {
      process.stderr.write(`Ollama could not select ${process.env.OLLAMA_TASK_MODEL}.\n`);
      ctx.shutdown();
      return;
    }
    if (await selectTools(ctx)) {
      if (ctx.mode === "rpc") ctx.ui.setStatus("ollama.cli.policy", "ready");
      else if (ctx.mode === "tui") {
        configureOllamaEditor(ctx, () => run.history);
        rememberModel(ctx);
        await activeReviewer(ctx);
      }
    } else if (ctx.mode === "tui") {
      process.stderr.write("Ollama task tools could not initialize.\n");
      ctx.shutdown();
    }
  });
  agent.on("model_select", async (_, ctx) => {
    checkAllocation = undefined;
    await selectTools(ctx);
    if (!switching) rememberModel(ctx);
    if (ctx.mode === "tui") await activeReviewer(ctx);
  });
  agent.on("input", (event, ctx) => {
    if (loginCommand.test(event.text)) {
      ctx.ui.notify(signinHint, "info");
      return {action: "handled"};
    }
    if (ctx.model?.provider !== "ollama" || (!cloudEnabled && inCloud(ctx.model))) {
      ctx.ui.notify("Choose an available Ollama model with /local.", "error");
      return {action: "handled"};
    }
  });

  for (const command of ["bye", "exit"]) {
    agent.registerCommand(command, {description: "Exit Ollama", handler: async (_, ctx) => ctx.shutdown()});
  }

  for (const command of ["cloud", "local"]) {
    const cloud = command === "cloud";
    agent.registerCommand(command, {
      description: `Continue this conversation with a ${command} Ollama model`,
      async handler(args, ctx) {
        try {
          if (cloud && !cloudEnabled) throw new Error("Ollama Cloud is disabled.");
          await ctx.waitForIdle();
          const previous = ctx.model;
          const modelId = args.trim();
          if (!modelId && previous?.provider === "ollama" && inCloud(previous) === cloud) return;
          const models = ctx.modelRegistry.getAvailable().filter(m => m.provider === "ollama" && inCloud(m) === cloud);
          const defaultId = cloud ? "kimi-k3.1-pro:cloud" : process.env.OLLAMA_TASK_DEFAULT_LOCAL;
          const cloudId = modelId.replace(/^cloud\//, "").replace(/:cloud$/i, "").replace(/(:[^/:]+)-cloud$/i, "$1").replace(/:latest$/, "") + ":cloud";
          const preferences = modelId ? (cloud ? [modelId, cloudId] : [modelId]) : [recent.get(cloud), defaultId];
          let target: SessionModel | undefined;
          for (const id of preferences) {
            if (!id) continue;
            const localId = id.replace(/:local$/i, "").replace(/:latest$/, "") + ":local";
            target = models.find(m => m.id === id || (!cloud && (m.id === localId || m.id.replace(/:latest$/, "") === id)));
            if (target) break;
          }
          if (!target && modelId) throw new Error(`Model ${modelId} is unavailable for /${command}.`);
          if (!models.length) throw new Error(cloud ? "Sign in to Ollama or set OLLAMA_API_KEY to use a cloud model." : "Pull a local chat model first.");
          if (!target) {
            const id = models.length === 1 ? models[0].id : await ctx.ui.select("Continue with a " + command + " model", models.map(m => m.id));
            target = models.find(m => m.id === id);
            if (!target) return;
          }
          const direct = target.baseUrl.replace(/\/$/, "") === "https://ollama.com/v1";
          if (cloud && !direct) {
            const account = await serverInfo("/api/me", {});
            if (!account.name && !account.email) throw new Error("Run ollama signin before switching to cloud.");
          }
          let failure: string | undefined;
          if (previous?.id === target.id && previous.provider === target.provider) return;
          const unsubscribe = agent.events.on("ollama:model-preparation-failed", data => {
            const result = data as {id: string; message: string};
            if (result.id === target?.id) failure = result.message;
          });
          try {
            switching = true;
            if (!await agent.setModel(target)) throw new Error("Could not select " + target.id);
            if (failure) {
              if (!previous || !await agent.setModel(previous)) ctx.shutdown();
              throw new Error(failure);
            }
          } finally {
            switching = false;
            unsubscribe();
          }
          rememberModel(ctx);
          if (cloud) ctx.ui.notify("The next request sends this conversation to Ollama Cloud.", "info");
        } catch (err) {
          ctx.ui.notify(err instanceof Error ? err.message : String(err), "error");
        }
      },
    });
  }

  agent.on("tool_call", async (event, ctx) => {
    if (run.format) return {block: true, reason: "Tool calls are disabled in JSON output mode."};
    if (!canUseTools(ctx)) return {block: true, reason: "Tools are disabled for this chat."};
    if (mode === "full") return;
    try {
      let preview: string;
      if (isToolCallEventType("read", event)) {
        const path = await realpath(toolPath(ctx.cwd, event.input.path));
        event.input.path = path;
        const sensitive = /(?:^|[/\\])(?:\.ssh|\.aws|\.gnupg|\.kube|\.docker|\.env(?:\.[^/\\]*)?|\.netrc|\.npmrc|\.pypirc|\.git-credentials|credentials(?:\.[^/\\]*)?|id_(?:rsa|dsa|ecdsa|ed25519)[^/\\]*|[^/\\]+\.(?:pem|key|p12|pfx|kdbx))(?:[/\\]|$)/i.test(path);
        if ((mode !== "auto" || !sensitive) && await inFolder(ctx.cwd, path)) return;
        preview = path;
      } else if (isToolCallEventType("bash", event)) {
        preview = event.input.command;
      } else if (isToolCallEventType("edit", event)) {
        event.input.path = await realpath(toolPath(ctx.cwd, event.input.path));
        preview = event.input.path + "\n" + event.input.edits.map(edit => changes(edit.oldText, edit.newText)).join("\n");
      } else if (isToolCallEventType("write", event)) {
        let previous = "";
        event.input.path = toolPath(ctx.cwd, event.input.path);
        try {
          event.input.path = await realpath(event.input.path);
          if (!(await stat(event.input.path)).isFile()) return {block: true, reason: "Expected a regular file."};
          previous = await readFile(event.input.path, "utf8");
        } catch (err) {
          if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
        }
        preview = event.input.path + "\n" + changes(previous, event.input.content);
      } else {
        return;
      }
      const key = JSON.stringify([event.toolName, event.input]);
      const prior = denied.get(key);
      if (prior) return {block: true, reason: prior};
      let explanation = "";
      const target = "path" in event.input && typeof event.input.path === "string" ? await fileTarget(event.input.path) : undefined;
      if (mode === "auto" && target && !await inFolder(ctx.cwd, target)) {
        explanation = "This action needs your approval because the file is outside the working folder.";
      }
      const reviewer = explanation ? undefined : await activeReviewer(ctx);
      if (reviewer) {
        try {
          const decision = await reviewAction(ctx.cwd, task, event.toolName, event.input, ctx.signal, reviewer);
          ctx.signal?.throwIfAborted();
          const critical = decision.risk_level === "critical";
          const allowed = decision.outcome === "allow";
          if (allowed) {
            if (!target || await fileTarget((event.input as {path: string}).path) === target && await inFolder(ctx.cwd, target)) return;
            throw new Error("The file target changed during review.");
          }
          explanation = "Auto review denied: " + decision.rationale;
          if (critical || (ctx.mode !== "tui" && process.env.OLLAMA_RUN_HEADLESS === "true")) {
            denied.set(key, explanation);
            if (process.env.OLLAMA_RUN_HEADLESS === "true") ctx.ui.setStatus("ollama.cli.approval_error", explanation);
            else ctx.ui.notify(explanation.replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f]/g, "�"), "warning");
            ctx.abort();
            return {block: true, reason: explanation};
          }
        } catch (err) {
          if (ctx.signal?.aborted) return {block: true, reason: "Review cancelled."};
          explanation = "Auto review failed: " + (err instanceof Error ? err.message : String(err));
          if (!ctx.hasUI) return {block: true, reason: explanation};
        }
      }
      const message = (explanation ? explanation + "\n\n" : "") + preview;
      if (!await ctx.ui.confirm("Allow " + event.toolName + "?", message.replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f]/g, "�"), {signal: ctx.signal})) {
        const reason = (explanation ? explanation + "\n" : "") + "The user declined the tool call. The tool did not run. Do not retry this call; choose another approach or ask the user how to proceed.";
        denied.set(key, reason);
        return {block: true, reason};
      }
    } catch {
      return { block: true, reason: "Ollama could not preview or approve this tool call." };
    }
  });

  agent.on("tool_result", (event, ctx) => {
    const usage = ctx.getContextUsage();
    const window = usage?.contextWindow ?? ctx.model?.contextWindow;
    if (!window) return;
    const free = window - (usage?.tokens ?? 0);
    const smallLocal = ctx.model && !inCloud(ctx.model) && window <= 32768;
    let remaining = Math.max(0, Math.min(32000, Math.floor(free / 3)));
    if (smallLocal) {
      const reserve = Math.ceil(window / 5);
      const pageTokens = Math.min(reserve, free - Math.ceil(window / 16), Math.max(256, free - reserve));
      remaining = Math.max(0, pageTokens * 2);
    }
    const offset = event.toolName === "read" && !event.isError ? Number(event.input.offset ?? 1) : undefined;
    const details = event.details as {fullOutputPath?: string; truncation?: ReadTruncation} | undefined;
    let changed = false;
    const content = event.content.map(block => {
      if (block.type !== "text") return block;
      const readLimit = typeof event.input.limit === "number" ? event.input.limit : undefined;
      const text = offset === undefined
        ? shortenToolText(block.text, remaining, undefined, event.toolName === "bash" ? details?.fullOutputPath : undefined)
        : readResultText(block.text, remaining, offset, readLimit, details?.truncation);
      remaining = Math.max(0, remaining - Buffer.byteLength(text));
      if (text === block.text) return block;
      changed = true;
      return {type: "text" as const, text};
    });
    if (changed) return {content};
  });
}
