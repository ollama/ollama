import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@earendil-works/pi-coding-agent";

type ChatMessage = {role: "user" | "assistant" | "system"; content: string; images?: string[]};
type Parameter = number | boolean | string[];
type RunSettings = {
  system: string; parameters: Record<string, Parameter>; history: boolean; verbose: boolean;
  wordWrap: boolean; format: boolean; loaded: ChatMessage[];
};
const setHelp = "/set parameter <name> <value> · system <text> · format json · noformat · verbose · quiet · history · nohistory · wordwrap · nowordwrap · think [level] · nothink";
const showHelp = "/show info | license | modelfile | parameters | system | template";
const settingEntry = "ollama.run.settings";
const fields: Record<string, string> = {temperature: "temperature", top_p: "top_p", seed: "seed", stop: "stop",
  num_predict: "max_tokens", presence_penalty: "presence_penalty", frequency_penalty: "frequency_penalty"};

function parseParameter(name: string, values: string[]): Parameter {
  if (!values.length) throw new Error("Usage: /set parameter <name> <value>");
  if (name === "stop") return values;
  const value = values[0];
  if (name === "use_mmap") {
    if (/^(true|t|1)$/i.test(value)) return true;
    if (/^(false|f|0)$/i.test(value)) return false;
  } else if (["num_keep", "seed", "num_predict", "top_k", "repeat_last_n", "num_ctx", "num_batch", "num_gpu", "main_gpu", "num_thread", "draft_num_predict"].includes(name)) {
    if (/^[+-]?\d+$/.test(value) && Number.isSafeInteger(Number(value))) return Number(value);
  } else if (["top_p", "min_p", "typical_p", "temperature", "repeat_penalty", "presence_penalty", "frequency_penalty"].includes(name)) {
    if (Number.isFinite(Number(value))) return Number(value);
  } else throw new Error("Unknown parameter: " + name);
  throw new Error("Invalid value for " + name + ": " + value);
}

async function daemon(path: string, body: object, signal?: AbortSignal) {
  const response = await fetch(new URL(path, process.env.OLLAMA_HOST), {
    method: "POST", redirect: "error", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body), signal,
  });
  const result = await response.json();
  if (!response.ok || result.error) throw new Error(result.error || "Ollama returned HTTP " + response.status);
  return result;
}

function transcript(ctx: ExtensionContext): ChatMessage[] {
  const messages: ChatMessage[] = [];
  for (const entry of ctx.sessionManager.getBranch()) {
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role !== "user" && message.role !== "assistant") continue;
    const content = typeof message.content === "string" ? message.content : message.content
      .filter(part => part.type === "text").map(part => part.text).join("");
    const images = typeof message.content === "string" ? [] : message.content
      .flatMap(part => part.type === "image" ? [part.data] : []);
    if (content || images.length) messages.push({role: message.role, content, ...(images.length ? {images} : {})});
  }
  return messages;
}

export function runCommands(agent: ExtensionAPI, canUseTools: (ctx: ExtensionContext) => boolean, updateTools: (ctx: ExtensionContext) => Promise<void>) {
  const settings: RunSettings = {system: process.env.OLLAMA_RUN_MODEL_SYSTEM || "", parameters: {}, history: process.env.OLLAMA_RUN_NOHISTORY !== "true",
    wordWrap: process.env.OLLAMA_RUN_NOWORDWRAP !== "true", verbose: process.env.OLLAMA_RUN_VERBOSE === "true", format: process.env.OLLAMA_RUN_JSON === "true", loaded: []};
  agent.registerMarkdownTransformer(text => settings.wordWrap ? text : text
    .replace(/([\\`*_{}\[\]()#+.!<>|~=-])/g, "\\$1")
    .replaceAll(" ", "\u00a0").replaceAll("\n", "  \n"), {messageTypes: ["assistant"]});
  agent.on("session_start", async (_, ctx) => {
    const saved = ctx.sessionManager.getBranch().findLast(entry => entry.type === "custom" && entry.customType === settingEntry);
    if (saved?.type === "custom") {
      const {id, options} = saved.data as {id: string; options: RunSettings};
      Object.assign(settings, options);
      if (ctx.model?.id !== id) {
        const model = ctx.modelRegistry.find("ollama", id);
        if (!model || !await agent.setModel(model)) throw new Error("Could not load Ollama model " + id);
      }
    }
  });
  agent.on("before_agent_start", (event, ctx) => {
    const identity = ctx.model ? `You are ${ctx.model.id}, running in Ollama.` : "You are running in Ollama.";
    const date = new Date().toLocaleDateString("en-US", {dateStyle: "full"});
    let prompt = `${identity} Today is ${date}. Answer the user directly. Be concise and specific.`;
    if (!settings.format && canUseTools(ctx)) {
      event.systemPromptOptions.customPrompt = [prompt,
        "When the user asks you to do something, use the available tools to carry it through. Read relevant files before changing them. Work in the current directory unless the user asks you to work elsewhere. For facts that may have changed, check a current source when you can and say when you’re unsure.",
        "Explain the intended effect before a destructive action. Respect denied approvals. Verify your work when possible, then tell the user what changed, what you checked, and anything still unresolved.",
      ].join("\n\n");
      prompt = event.systemPrompt;
    }
    return {systemPrompt: settings.system ? prompt + "\n\n" + settings.system : prompt};
  });
  agent.on("before_provider_request", (event, ctx) => {
    const payload = {...event.payload as Record<string, any>};
    for (const [name, value] of Object.entries(settings.parameters)) {
      if (Object.hasOwn(fields, name)) payload[fields[name]] = value;
    }
    if (settings.format) payload.response_format = {type: "json_object"};
    if (settings.format || !canUseTools(ctx)) {
      delete payload.tools;
      delete payload.tool_choice;
    }
    return payload;
  });
  let started = 0, first = 0;
  agent.on("message_start", event => { if (event.message.role === "assistant") { started = Date.now(); first = 0; } });
  agent.on("message_update", event => {
    if (!first && event.assistantMessageEvent.type.endsWith("_delta")) first = Date.now();
  });
  agent.on("message_end", (event, ctx) => {
    if (!settings.verbose || ctx.mode !== "tui" || event.message.role !== "assistant") return;
    const u = event.message.usage;
    const now = Date.now(), evaluation = first ? now - first : 0;
    const lines = ["total duration: " + (now - started) + "ms", "prompt eval count: " + (u.input + u.cacheRead) + " token(s)", "eval count: " + u.output + " token(s)"];
    if (first) lines.push("prompt eval duration: " + (first - started) + "ms", "eval duration: " + evaluation + "ms");
    if (evaluation > 0) lines.push("eval rate: " + (u.output * 1000 / evaluation).toFixed(2) + " tokens/s");
    ctx.ui.notify(lines.join("\n"), "info");
  });

  function command(name: string, description: string, handler: (args: string, ctx: ExtensionCommandContext) => Promise<string | void>) {
    agent.registerCommand(name, {description, handler: async (args, ctx) => {
      try {
        const message = await handler(args.trim(), ctx);
        if (message) ctx.ui.notify(message, "info");
      } catch (error) { ctx.ui.notify(error instanceof Error ? error.message : String(error), "error"); }
    }});
  }
  command("set", "Set Ollama session options", async (args, ctx) => {
    const [key, name, ...values] = args.split(/\s+/);
    switch (key) {
      case "parameter":
        settings.parameters[name] = parseParameter(name, values);
        return "Set parameter " + name + " to " + values.join(", ") + (Object.hasOwn(fields, name) ? "." : ". Saved with the model. The agent does not send this parameter per request.");
      case "system":
        if (!name) return setHelp;
        settings.system = args.replace(/^system\s+/, "").replace(/^"""([\s\S]*)"""$/, "$1");
        return "Set system message.";
      case "format":
        if (name !== "json") return "Usage: /set format json";
        settings.format = true; await updateTools(ctx); return "Set JSON mode.";
      case "noformat": settings.format = false; await updateTools(ctx); return "Disabled format.";
      case "verbose": case "quiet": settings.verbose = key === "verbose"; return "Set " + key + " mode.";
      case "wordwrap": case "nowordwrap": settings.wordWrap = key === "wordwrap"; return "Set " + key + " mode.";
      case "history": case "nohistory": settings.history = key === "history"; return "Set " + key + " mode.";
      case "think": case "nothink": {
        const level = key === "nothink" ? "off" : name || "medium";
        if (!["off","minimal","low","medium","high","xhigh"].includes(level)) throw new Error("Unknown thinking level: " + level);
        agent.setThinkingLevel(level as Parameters<typeof agent.setThinkingLevel>[0]);
        return "Set thinking to " + agent.getThinkingLevel() + ".";
      }
      default: return setHelp;
    }
  });
  async function ollama(args: string[], ctx: ExtensionCommandContext) {
    const result = await agent.exec(process.env.OLLAMA_RUN_EXECUTABLE!, args, {signal: ctx.signal});
    if (result.code !== 0) throw new Error(result.stderr.trim() || "Ollama command failed.");
    return result.stdout.trimEnd();
  }
  command("show", "Show Ollama model information", async (field, ctx) => {
    if (!["info", "license", "modelfile", "parameters", "system", "template"].includes(field)) return showHelp;
    if (field === "info" && ctx.model) return ollama(["show", "--", ctx.model.id], ctx);
    const info = await daemon("/api/show", {model: ctx.model?.id, system: settings.system, options: settings.parameters}, ctx.signal);
    if (field === "system") return settings.system || info.system || "No system message was specified for this model.";
    if (field === "parameters") return [info.parameters || "No model-defined parameters.", ...Object.entries(settings.parameters).map(([k,v]) => k + " " + v)].join("\n");
    return String(info[field] || "No " + field + " was specified for this model.");
  });
  command("list", "List installed Ollama models", async (prefix, ctx) =>
    ollama(prefix ? ["list", "--", prefix] : ["list"], ctx));
  command("save", "Save this conversation as an Ollama model", async (name, ctx) => {
    if (!name || /\s/.test(name)) return "Usage: /save <model>";
    const model = ctx.model?.id;
    const info = await daemon("/api/show", {model}, ctx.signal);
    let from = info.details?.parent_model || model;
    if (model?.endsWith(":cloud") && !from.endsWith(":cloud")) from = model;
    await daemon("/api/create", {model: name, from, stream: false, system: settings.system,
      parameters: settings.parameters, messages: [...settings.loaded, ...transcript(ctx)]}, ctx.signal);
    return "Created new model '" + name + "'.";
  });
  async function reset(ctx: ExtensionCommandContext, id: string, next: RunSettings, notice: string) {
    await ctx.waitForIdle();
    await ctx.newSession({
      setup: async sm => { sm.appendModelChange("ollama", id); sm.appendCustomEntry(settingEntry, {id, options: next}); },
      withSession: async fresh => { fresh.ui.notify(notice, "info"); },
    });
  }
  command("clear", "Clear session context", async (_, ctx) => {
    if (ctx.model) await reset(ctx, ctx.model.id, {...settings}, "Cleared session context.");
  });
  command("load", "Load an Ollama model and its saved conversation", async (name, ctx) => {
    if (!name || /\s/.test(name)) return "Usage: /load <model>";
    const info = await daemon("/api/show", {model: name}, ctx.signal);
    const cloud = Boolean(info.remote_model || info.remote_host || name.endsWith(":cloud"));
    if (cloud && process.env.OLLAMA_TASK_NO_CLOUD === "1") throw new Error("Cloud is disabled.");
    const id = name.replace(/:(local|cloud)$/i, "").replace(/:latest$/, "") + (cloud ? ":cloud" : ":local");
    let model = ctx.modelRegistry.find("ollama", id);
    if (!model && process.env.OLLAMA_RUN_STATIC_REGISTRY === "true") {
      const file = join(process.env.PI_CODING_AGENT_DIR!, "models.json");
      const config = JSON.parse(await readFile(file, "utf8"));
      const provider = config.providers.ollama;
      const window = Object.entries(info.model_info || {}).find(([key, value]) => key.endsWith(".context_length") && typeof value === "number");
      provider.models.push({id, ...(window ? {contextWindow: window[1]} : {}), input: info.capabilities?.includes("vision") ? ["text", "image"] : ["text"],
        reasoning: info.capabilities?.includes("thinking") ?? false, samplingParams: {model: name}});
      await writeFile(file, JSON.stringify(config), {mode: 0o600});
      agent.registerProvider("ollama", provider);
      model = ctx.modelRegistry.find("ollama", id);
    }
    if (!model) {
      await ctx.modelRegistry.refresh({providers: ["ollama"], allowNetwork: true, force: true, signal: AbortSignal.timeout(15000)});
      model = ctx.modelRegistry.find("ollama", id);
    }
    if (!model) throw new Error("Ollama model is unavailable in this session: " + name);
    await reset(ctx, id, {...settings, system: info.system || "", loaded: info.messages || []}, "Loaded model '" + name + "'.");
  });
  for (const name of ["?", "help"]) command(name, "Show Ollama command help", async args => {
    if (/^shortcuts?$/.test(args)) return "Use /hotkeys to show keyboard shortcuts.";
    if (args.replace(/^\//, "") === "set") return setHelp;
    if (args.replace(/^\//, "") === "show") return showHelp;
    return "/save <model> · /load <model> · /clear · /list · /show · /set · /model · /local · /cloud · /reviewer · /bye\nUse /hotkeys for keyboard shortcuts.";
  });
  return settings;
}
