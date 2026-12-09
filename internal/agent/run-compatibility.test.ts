import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const binary = process.env.OLLAMA_TEST_RUN_BINARY || fileURLToPath(new URL(process.platform === "win32" ? "../../ollama.exe" : "../../ollama", import.meta.url));

test("ollama run uses the Pi policy and preserves Ollama conversation commands", {timeout: 60000}, async t => {
  const dir = await mkdtemp(join(tmpdir(), "ollama-run-"));
  t.after(() => rm(dir, {recursive: true, force: true}));
  await writeFile(join(dir, "AGENTS.md"), "Project context marker: hazelnut.\n");
  const info = {capabilities: ["completion", "tools"], details: {context_length: 8192}, model_info: {"fixture.context_length": 8192}};
  const tags = ["fixture:latest", "plain:latest", "cloud/literal:latest"];
  const modelInfo = (name: string) => name.startsWith("plain:") || name === "plain" ? {...info, capabilities: ["completion"]} : info;
  const requests: any[] = [];
  let allocation = 8192;
  const grades: string[] = [];
  let saved: any;
  let write = false;
  let rejectReview = false;
  let failInference = false;
  const server = createServer(async (req, res) => {
    let text = "";
    for await (const chunk of req) text += chunk;
    const body = text ? JSON.parse(text) : {};
    res.setHeader("Content-Type", "application/json");
    switch (req.url) {
      case "/": return res.end();
      case "/api/tags": return res.end(JSON.stringify({models: tags.map(name => ({name, digest: "0123456789abcdef", ...modelInfo(name)}))}));
      case "/api/ps": return res.end(JSON.stringify({models: tags.map(name => ({name, context_length: allocation}))}));
      case "/api/show": return res.end(JSON.stringify({...modelInfo(body.model), ...(saved && body.model.startsWith("saved") ? {messages: saved.messages, system: saved.system} : {})}));
      case "/api/create": saved = body; tags.push("saved:latest"); return res.end('{"status":"success"}');
      case "/api/chat":
        grades.push(body.model);
        if (rejectReview) {
          res.statusCode = 400;
          return res.end(JSON.stringify({error: "the prompt exceeds the model's context length"}));
        }
        return res.end(JSON.stringify({done: true, message: {content: '{"outcome":"allow"}'}}));
      case "/api/generate": return res.end('{"done":true}');
      case "/api/experimental/model-recommendations": return res.end("{}");
      case "/api/me": return res.end("{}");
      case "/v1/chat/completions": {
        requests.push(body);
        if (failInference) {
          res.statusCode = 400;
          return res.end(JSON.stringify({error: {message: "the model failed"}}));
        }
        const call = write && body.messages.at(-1).role !== "tool";
        const delta = call ? {tool_calls: [{index: 0, id: "write-1", type: "function",
          function: {name: "write", arguments: JSON.stringify({path: "result.txt", content: rejectReview ? "unreviewed" : "done"})}}]} : {content: "Done."};
        res.setHeader("Content-Type", "text/event-stream");
        for (const choice of [{index: 0, delta: {role: "assistant", ...delta}, finish_reason: null},
          {index: 0, delta: {}, finish_reason: call ? "tool_calls" : "stop"}]) {
          res.write("data: " + JSON.stringify({model: body.model, choices: [choice], usage: {prompt_tokens: 12, completion_tokens: 3, total_tokens: 15}}) + "\n\n");
        }
        return res.end("data: [DONE]\n\n");
      }
      default: res.statusCode = 404; return res.end("{}");
    }
  });
  await new Promise<void>((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  t.after(() => {server.closeAllConnections(); server.close();});
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  const env = {...process.env, OLLAMA_HOST: "http://127.0.0.1:" + address.port, OLLAMA_NO_CLOUD: "1",
    OLLAMA_API_KEY: "", PI_OFFLINE: "1"};
  async function run(args: string[], stdin: string) {
    const proc = spawn(binary, ["run", ...args], {cwd: dir, env});
    t.after(() => proc.kill());
    let stdout = "", stderr = "";
    proc.stdout.on("data", chunk => stdout += chunk);
    proc.stderr.on("data", chunk => stderr += chunk);
    proc.stdin.end(stdin);
    const code = await new Promise((resolve, reject) => proc.once("error", reject).once("close", resolve));
    return {code, stdout, stderr};
  }
  const first = await run(["fixture:local", "--verbose=false"], "read the project context");
  assert.equal(first.code, 0, first.stderr);
  assert.equal(first.stdout, "Done.\n\n");
  assert.doesNotMatch(first.stderr, /duration:/);
  assert.equal(requests.at(-1).tools, undefined);
  assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /hazelnut/);
  const autoOff = await run(["fixture", "--auto=false", "hello"], "");
  assert.equal(autoOff.code, 0, autoOff.stderr);
  assert.equal(requests.at(-1).tools, undefined);
  const withTools = await run(["fixture", "--auto", "--think=false", "read the project context"], "");
  assert.equal(withTools.code, 0, withTools.stderr);
  assert.match(JSON.stringify(requests.at(-1).messages), /hazelnut/);
  assert.ok(requests.at(-1).tools?.some((tool: any) => tool.function.name === "read"));
  const plain = await run(["plain", "hello"], "");
  assert.equal(plain.code, 0, plain.stderr);
  assert.match(requests.at(-1).model, /^plain/);
  assert.equal(requests.at(-1).tools, undefined);
  assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /hazelnut/);
  const system = () => requests.at(-1).messages.find((message: {role: string}) => message.role === "system").content as string;
  const date = new Date().toLocaleDateString("en-US", {dateStyle: "full"});
  const intro = (model: string) => `You are ${model}, running in Ollama. Today is ${date}. Answer the user directly. Be concise and specific.`;
  assert.equal(system(), intro("plain:local"));
  const json = await run(["fixture", "--format", "json", "hello"], "");
  assert.equal(json.code, 0, json.stderr);
  assert.deepEqual(requests.at(-1).response_format, {type: "json_object"});
  assert.equal(system(), intro("fixture:local"));
  assert.equal(requests.at(-1).tools, undefined);
  assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /hazelnut/);
  failInference = true;
  const failed = await run(["fixture", "hello"], "");
  assert.notEqual(failed.code, 0);
  assert.match(failed.stderr, /the model failed/);
  failInference = false;
  const namespaced = await run(["cloud/literal", "hello"], "");
  assert.equal(namespaced.code, 0, namespaced.stderr);
  assert.match(requests.at(-1).model, /^cloud\/literal(?::latest|:local)?$/);
  write = true;
  // The fixture deliberately emits a write even when the request offers no tools.
  const beforeWrite = requests.length;
  await run(["fixture", "write the result"], "");
  assert.ok(requests.length > beforeWrite);
  assert.equal(requests[beforeWrite].tools, undefined);
  await assert.rejects(readFile(join(dir, "result.txt")), {code: "ENOENT"});
  assert.deepEqual(grades, []);
  const denied = await run(["fixture", "--permission-mode", "ask", "write the result"], "");
  assert.notEqual(denied.code, 0);
  assert.match(denied.stderr, /no terminal to ask/);
  const withoutReviewer = await run(["fixture", "--auto", "write the result"], "");
  assert.notEqual(withoutReviewer.code, 0);
  assert.match(withoutReviewer.stderr, /no terminal to ask/);
  const allowed = await run(["fixture", "--yolo", "--verbose", "write the result"], "");
  assert.equal(allowed.code, 0, allowed.stderr);
  assert.match(allowed.stderr, /prompt eval count:/);
  assert.equal(await readFile(join(dir, "result.txt"), "utf8"), "done");
  assert.deepEqual(grades, []);
  const conflict = await run(["fixture", "--auto", "--yolo", "write the result"], "");
  assert.notEqual(conflict.code, 0);
  assert.match(conflict.stderr, /auto.*yolo.*none of the others can be/);
  allocation = 131072;
  info.model_info["fixture.context_length"] = allocation;
  info.details.context_length = allocation;
  const reviewed = await run(["fixture", "--auto", "write using the local reviewer"], "");
  assert.equal(reviewed.code, 0, reviewed.stderr);
  assert.doesNotMatch(reviewed.stderr, /graded by|auto review allowed|compact allow/i);
  assert.deepEqual(grades, ["fixture:local"]);
  rejectReview = true;
  const overContext = await run(["fixture", "--auto", "attempt a write that exceeds the reviewer's context"], "");
  assert.notEqual(overContext.code, 0);
  assert.match(overContext.stderr, /no terminal to ask/);
  assert.equal(await readFile(join(dir, "result.txt"), "utf8"), "done");
  rejectReview = false;
  write = false;

  const provider = process.env.OLLAMA_TEST_AGENT_PROVIDER;
  if (!provider) {
    const models = tags.map(name => ({id: name.replace(/:latest$/, ":local"), contextWindow: allocation,
      samplingParams: {model: name}}));
    await writeFile(join(dir, "models.json"), JSON.stringify({providers: {
      ollama: {api: "openai-completions", apiKey: "ollama", baseUrl: env.OLLAMA_HOST + "/v1", models},
    }}));
  }
  const proc = spawn(process.env.OLLAMA_AGENT || "pi", ["--mode", "rpc", "--no-session", "--no-extensions",
    "--no-skills", "--no-mcp", "--no-approve", ...(provider ? ["--extension", provider] : []), "--extension",
    fileURLToPath(new URL("./policy.ts", import.meta.url)), "--provider", "ollama", "--model", "fixture:local"],
    {cwd: dir, env: {...env, PI_CODING_AGENT_DIR: dir, OLLAMA_TASK_NO_CLOUD: "1", OLLAMA_RUN_CLI: "true", OLLAMA_RUN_STATIC_REGISTRY: String(!provider), OLLAMA_RUN_MODEL_TOOLS: "true",
      OLLAMA_TASK_SOURCE_LABELS: "true", OLLAMA_TASK_MODEL: "fixture:local", OLLAMA_RUN_EXECUTABLE: binary}});
  t.after(() => proc.kill());
  const lines = createInterface({input: proc.stdout})[Symbol.asyncIterator]();
  async function prompt(message: string) {
    proc.stdin.write(JSON.stringify({type: "prompt", message}) + "\n");
    const notices: string[] = [];
    let ack = false, done = false;
    while (!ack || !done) {
      const next = await lines.next();
      assert.ok(!next.done, "Pi exited during " + message);
      const event = JSON.parse(next.value);
      assert.notEqual(event.type, "extension_error", event.error);
      if (event.type === "extension_ui_request" && event.method === "notify") notices.push(event.message);
      if (event.type === "agent_settled") done = true;
      if (event.type === "response" && event.command === "prompt") {
        assert.ok(event.success, event.error); ack = true;
        if (event.data?.disposition === "handled") done = true;
      }
    }
    return notices.join("\n");
  }
  assert.match(await prompt("/list"), /NAME\s+ID\s+SIZE\s+MODIFIED/);
  assert.match(await prompt("/reviewer auto"), /fixture:local on your Ollama server/);
  await prompt("/set parameter temperature 0.4");
  await prompt("/set system Use metric units.");
  await prompt("/set format json");
  await prompt("first turn");
  assert.equal(requests.at(-1).temperature, 0.4);
  assert.deepEqual(requests.at(-1).response_format, {type:"json_object"});
  assert.equal(requests.at(-1).tools, undefined);
  assert.match(JSON.stringify(requests.at(-1).messages), /Use metric units/);
  assert.match(await prompt("/save saved"), /Created new model/);
  assert.equal(saved.from, "fixture:local");
  assert.deepEqual(saved.messages, [{role:"user", content:"first turn"}, {role:"assistant", content:"Done."}]);
  assert.match(await prompt("/load saved"), /Loaded model/);
  await prompt("/set noformat");
  assert.match(await prompt("/reviewer"), /saved:local on your Ollama server/);
  await prompt("second turn");
  assert.match(requests.at(-1).model, /^saved/);
  assert.match(await prompt("/clear"), /Cleared session context/);
  assert.match(await prompt("/reviewer"), /saved:local on your Ollama server/);
  await prompt("third turn");
  assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /second turn/);
  await prompt("/local plain");
  await prompt("hello without tools");
  assert.ok(system().startsWith(intro("plain:local")));
  assert.doesNotMatch(system(), /Respect denied approvals/);
  assert.match(requests.at(-1).model, /^plain/);
  assert.equal(requests.at(-1).tools, undefined);
  assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /hazelnut/);
  await prompt("/local fixture");
  await prompt("hello with tools");
  assert.ok(system().startsWith(intro("fixture:local")));
  assert.match(system(), /Respect denied approvals/);
  assert.ok(requests.at(-1).tools?.some((tool: any) => tool.function.name === "read"));
  assert.match(JSON.stringify(requests.at(-1).messages), /hazelnut/);
});
