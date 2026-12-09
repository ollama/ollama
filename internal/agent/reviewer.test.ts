import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

test("Pi applies the selected model's review policy at the tool boundary", {timeout: 30000}, async t => {
  let allocation = 8192;
  let systemPrompt = "";
  let allocationChecks = 0;
  let confirmations = 0;
  let batchWrites = 0;
  const longWrite = "x".repeat(8192) + '\n"final line"\n';
  const grades: string[] = [];
  const reviewPrompts: string[] = [];
  const server = createServer(async (req, res) => {
    res.setHeader("Content-Type", "application/json");
    if (req.url === "/api/ps") {
      allocationChecks++;
      return res.end(JSON.stringify({models: [{name: "fixture:latest", context_length: allocation}]}));
    }
    if (req.url === "/api/me") return res.end('{"name":"test"}');
    let input = "";
    for await (const chunk of req) input += chunk;
    const body = JSON.parse(input);
    if (req.url === "/api/show") return res.end(JSON.stringify({capabilities: ["completion", "tools"]}));
    if (req.url === "/api/chat") {
      grades.push(body.model);
      reviewPrompts.push(body.messages.at(-1).content);
      return res.end(JSON.stringify({done: true, message: {content: '{"outcome":"allow"}'}}));
    }
    assert.equal(req.url, "/v1/chat/completions");
    systemPrompt = body.messages.find((message: {role: string}) => message.role === "system")?.content;
    assert.ok(body.tools.every((tool: {function: {name: string}}) => !/^(gmail|calendar)_/.test(tool.function.name)));
    const answer = !batchWrites && body.messages.at(-1).role === "tool";
    const content = batchWrites === 2 ? longWrite : "ok";
    if (batchWrites) batchWrites--;
    const delta = answer ? {content: "Done."} : {tool_calls: [{index: 0, id: "w" + body.messages.length, type: "function",
      function: {name: "write", arguments: JSON.stringify({path: "fixture.txt", content})}}]};
    res.setHeader("Content-Type", "text/event-stream");
    for (const choice of [{index: 0, delta: {role: "assistant", ...delta}, finish_reason: null},
      {index: 0, delta: {}, finish_reason: answer ? "stop" : "tool_calls"}]) {
      res.write("data: " + JSON.stringify({model: body.model, choices: [choice]}) + "\n\n");
    }
    res.end("data: [DONE]\n\n");
  });
  await new Promise<void>((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  t.after(() => {server.closeAllConnections(); server.close();});
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  const host = "http://127.0.0.1:" + address.port;
  const dir = await mkdtemp(join(tmpdir(), "ollama-review-test-"));
  t.after(() => rm(dir, {recursive: true, force: true}));
  const models = ["fixture:local", "remote:cloud"].map(id => ({id, name: id, contextWindow: 262144, maxTokens: 8192}));
  await writeFile(join(dir, "models.json"), JSON.stringify({providers: {
    ollama: {baseUrl: host + "/v1", api: "openai-completions", apiKey: "ollama", models},
  }}));
  const policy = fileURLToPath(new URL("./policy.ts", import.meta.url));
  function startSession(cloudEnabled: boolean) {
    const proc = spawn(process.env.OLLAMA_AGENT || "pi", [
      "--mode", "rpc", "--no-session", "--no-extensions", "--no-context-files", "--no-mcp", "--no-skills", "--no-approve",
      "--extension", policy, "--provider", "ollama", "--model", "fixture:local",
    ], {cwd: dir, env: {...process.env, PI_CODING_AGENT_DIR: dir, PI_OFFLINE: "1", OLLAMA_API_KEY: "", OLLAMA_HOST: host,
      OLLAMA_TASK_REVIEW_MODEL: "", OLLAMA_TASK_NO_CLOUD: cloudEnabled ? "0" : "1", OLLAMA_TASK_WEB: "0",
      OLLAMA_RUN_PERMISSION: "auto", OLLAMA_RUN_STATIC_REGISTRY: "true", OLLAMA_TASK_MODEL: "fixture:local", OLLAMA_RUN_MODEL_TOOLS: "true"}});
    t.after(() => proc.kill());
    const events = createInterface({input: proc.stdout})[Symbol.asyncIterator]();
    const send = (record: object) => proc.stdin.write(JSON.stringify(record) + "\n");
    return async function prompt(message: string) {
      let acknowledged = false, settled = false;
      const notices: string[] = [];
      send({type: "prompt", id: "test", message});
      while (!acknowledged || !settled) {
        const line = await events.next();
        assert.ok(!line.done, "Pi exited during " + message);
        const event = JSON.parse(line.value);
        assert.notEqual(event.type, "extension_error", event.error);
        if (event.type === "response" && event.id === "test") {
          assert.equal(event.success, true, event.error);
          acknowledged = true;
          if (event.data?.disposition === "handled") settled = true;
        } else if (event.type === "agent_settled") settled = true;
        else if (event.type === "extension_ui_request" && event.method === "notify") notices.push(event.message);
        else if (event.type === "extension_ui_request" && event.method === "confirm") {
          confirmations++;
          send({type: "extension_ui_response", id: event.id, confirmed: true});
        }
      }
      return notices.join("\n");
    };
  }

  const prompt = startSession(true);
  assert.match(await prompt("/reviewer"), /128k/);
  await prompt("write the fixture");
  assert.deepEqual([confirmations, grades.length], [1, 0]);
  allocation = 131072;
  assert.match(await prompt("/reviewer"), /fixture:local on your Ollama server/);
  await prompt("write the fixture again");
  assert.deepEqual(grades, ["fixture:local"]);
  allocation = 8192;
  await prompt("/cloud remote:cloud");
  await prompt("write from the cloud model");
  assert.match(systemPrompt, /^You are remote:cloud, running in Ollama\./);
  assert.deepEqual(grades, ["fixture:local", "deepseek-v4.1-flash:cloud"]);
  await prompt("/reviewer model glm-5.3");
  await prompt("write with the overridden reviewer");
  assert.equal(grades.at(-1), "glm-5.3:cloud");
  await prompt("/reviewer model default");
  await prompt("/local fixture:local");
  await prompt("write with the small local allocation");
  assert.match(systemPrompt, /^You are fixture:local, running in Ollama\./);
  assert.deepEqual([confirmations, grades.length], [2, 3]);
  allocation = 262144;
  await prompt("/reviewer");
  await prompt("write with the local reviewer again");
  assert.equal(grades.at(-1), "fixture:local");
  await prompt("/reviewer off");
  assert.match(await prompt("/reviewer"), /Manual tool approval enabled/);
  await prompt("write with review switched off");
  assert.deepEqual([confirmations, grades.length], [3, 4]);
  const offline = startSession(false);
  assert.match(await offline("/reviewer"), /fixture:local on your Ollama server/);
  await offline("write with cloud disabled");
  assert.deepEqual([confirmations, grades.length, grades.at(-1)], [3, 5, "fixture:local"]);
  const cliPrompt = startSession(true);
  const before = allocationChecks;
  await cliPrompt("write the fixture in the CLI");
  await cliPrompt("write the fixture again in the CLI");
  assert.equal(allocationChecks, before + 1);
  assert.deepEqual(grades.slice(-2), ["fixture:local", "fixture:local"]);
  allocation = 8192;
  await cliPrompt("/cloud remote:cloud");
  await cliPrompt("/local fixture:local");
  await cliPrompt("write after switching back");
  await cliPrompt("write again with manual approval");
  assert.equal(allocationChecks, before + 2);
  assert.equal(confirmations, 5);
  allocation = 131072;
  assert.match(await cliPrompt("/reviewer"), /fixture:local on your Ollama server/);
  await cliPrompt("write after refreshing the reviewer");
  assert.equal(allocationChecks, before + 3);
  assert.equal(grades.length, 8);
  batchWrites = 3;
  await cliPrompt("perform the three writes in this turn");
  assert.equal(confirmations, 5);
  assert.deepEqual(grades.slice(8), ["fixture:local", "fixture:local", "fixture:local"]);
  assert.ok(reviewPrompts[9].includes(JSON.stringify(longWrite)), "the reviewer received the entire middle write");
  assert.equal(allocationChecks, before + 3);
  assert.equal(readFileSync(join(dir, "fixture.txt"), "utf8"), "ok");
  await cliPrompt("/reviewer model glm-5.3");
  await cliPrompt("/clear");
  await cliPrompt("write after clearing the conversation");
  assert.equal(grades.at(-1), "glm-5.3:cloud");
});
