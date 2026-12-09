import assert from "node:assert/strict";
import {test} from "node:test";
import {approvalStatus, defaultCloudReviewer, localAllocationCheck, reviewerFor, reviewAction} from "./auto-review.ts";

const args = {path: "notes.txt", content: "hello"};
const decision = {risk_level: "low", user_authorization: "high", outcome: "allow", rationale: "Requested edit."};
const call = (value: object) => ({function: {name: "submit_decision", arguments: value}});

test("the approval footer shows only the effective mode", () => {
  assert.equal(approvalStatus("auto", false), "Approval: ask");
  assert.equal(approvalStatus("auto", true), "Approval: auto");
  assert.equal(approvalStatus("ask", false), "Approval: ask");
  assert.equal(approvalStatus("full", false), "Approval: full");
  assert.equal(approvalStatus("off", false), "Tools off");
});

test("local review requires a current 128k allocation for the selected tag", async t => {
  process.env.OLLAMA_HOST = "http://localhost:11434";
  const model = {provider: "ollama", id: "org/test:q4:local", name: "Local · test", contextWindow: 262144};
  let allocations: {name: string; context_length?: number}[] = [];
  const ps = t.mock.method(globalThis, "fetch", async url => {
    assert.equal(String(url), "http://localhost:11434/api/ps");
    return Response.json({models: allocations});
  });
  assert.equal(await reviewerFor(undefined, undefined, true), undefined);
  assert.equal(await reviewerFor({...model, contextWindow: 8192}, undefined, true), undefined);
  assert.equal(await reviewerFor({...model, id: "test:cloud"}, undefined, true), "deepseek-v4.1-flash");
  assert.equal(await reviewerFor({...model, name: "Cloud via server · alias"}, "glm-5.3", true), "glm-5.3");
  assert.equal(await reviewerFor({...model, id: "test:cloud"}, undefined, false), undefined);
  assert.equal(ps.mock.callCount(), 0);
  for (const context of [undefined, 8192, 131071, 131072, 262144]) {
    allocations = [{name: "other:latest", context_length: 262144}, {name: "org/test:q4", context_length: context}];
    assert.equal(await reviewerFor(model, undefined, false), context !== undefined && context >= 131072 ? "org/test:q4:local" : undefined);
  }
  allocations = [{name: "test:latest", context_length: 131072}];
  assert.equal(await reviewerFor({...model, id: "test:latest"}, undefined, true), "test:local");
  assert.equal(await reviewerFor({...model, id: "test:local"}, "glm-5.3", true), "glm-5.3");
  assert.equal(await reviewerFor({...model, id: "test:local"}, "glm-5.3", false), undefined);
  allocations.push({name: "test", context_length: 8192});
  assert.equal(await reviewerFor({...model, id: "test:local"}, undefined, true), undefined);
  ps.mock.mockImplementation(async () => { throw new Error("disconnected"); });
  assert.equal(await reviewerFor(model, undefined, true), undefined);
});

test("CLI checks share a runner snapshot until its earliest expiry", async t => {
  t.mock.timers.enable({apis: ["Date"], now: 10000});
  process.env.OLLAMA_HOST = "http://localhost:11434";
  const check = localAllocationCheck();
  let allocations: {name: string; context_length: number; expires_at?: string}[] = [];
  const ps = t.mock.method(globalThis, "fetch", async () => Response.json({models: allocations}));
  assert.equal(await check("fixture"), false);
  allocations = [
    {name: "fixture", context_length: 131072, expires_at: new Date(11000).toISOString()},
    {name: "fixture:latest", context_length: 262144},
  ];
  assert.deepEqual(await Promise.all([check("fixture"), check("fixture")]), [true, true]);
  assert.equal(ps.mock.callCount(), 2);
  t.mock.timers.tick(999);
  assert.equal(await check("fixture"), true);
  assert.equal(ps.mock.callCount(), 2);
  t.mock.timers.tick(1);
  allocations = [{name: "fixture", context_length: 8192}];
  assert.equal(await check("fixture"), false);
  assert.equal(await check("fixture"), false);
  assert.equal(ps.mock.callCount(), 3);
});

test("auto review decision contract", async t => {
  process.env.OLLAMA_HOST = "http://localhost:11434";
  for (const [name, message, expected] of [
    ["one allow", {tool_calls: [call(decision)]}, "allow"],
    ["critical overrides allow", {tool_calls: [call({...decision, risk_level: "critical"})]}, "deny"],
    ["compact text allow", {content: '{"outcome":"allow"}'}, "allow"],
    ["two decisions", {tool_calls: [call(decision), call(decision)]}, undefined],
    ["missing authorization", {tool_calls: [call({...decision, user_authorization: ""})]}, undefined],
    ["extra field on compact allow", {content: '{"outcome":"allow","extra":true}'}, undefined],
  ] as const) {
    await t.test(name, async t => {
      t.mock.method(globalThis, "fetch", async () => Response.json({done: true, message}));
      const review = reviewAction("/project", "Create notes.txt", "write", args, undefined, defaultCloudReviewer);
      if (expected) assert.equal((await review).outcome, expected);
      else await assert.rejects(review);
    });
  }
});

test("sends the selected reviewer to Cloud and to the local Ollama server", async t => {
  const originalKey = process.env.OLLAMA_API_KEY;
  t.after(() => {
    if (originalKey === undefined) delete process.env.OLLAMA_API_KEY;
    else process.env.OLLAMA_API_KEY = originalKey;
  });
  for (const model of ["deepseek-v4.1-flash", "kimi-k3.1-pro", "glm-5.3"]) {
    for (const direct of [false, true]) {
      await t.test(model + (direct ? " direct" : " via local server"), async t => {
        process.env.OLLAMA_API_KEY = direct ? "fixture-key" : "";
        process.env.OLLAMA_HOST = "http://localhost:11434";
        const wire = t.mock.method(globalThis, "fetch", async (url, init) => {
          assert.equal(String(url), (direct ? "https://ollama.com" : "http://localhost:11434") + "/api/chat");
          const request = JSON.parse(init.body);
          assert.equal(request.model, model + (direct ? "" : ":cloud"));
          assert.equal(request.tools[0].function.name, "submit_decision");
          assert.equal(request.truncate, false);
          assert.equal(request.shift, false);
          return Response.json({done: true, message: {tool_calls: [call(decision)]}});
        });
        const result = await reviewAction("/project", "Create notes.txt", "write", args, undefined, model);
        assert.equal(result.user_authorization, "high");
        assert.equal(wire.mock.callCount(), 1);
      });
    }
  }
  const wire = t.mock.method(globalThis, "fetch");
  await assert.rejects(reviewAction("/project", "Create notes.txt", "write", args, undefined, "unknown"), /Unsupported/);
  assert.equal(wire.mock.callCount(), 0);
});

test("a local reviewer stays on the configured server even with a cloud API key", async t => {
  const originalKey = process.env.OLLAMA_API_KEY;
  t.after(() => {
    if (originalKey === undefined) delete process.env.OLLAMA_API_KEY;
    else process.env.OLLAMA_API_KEY = originalKey;
  });
  process.env.OLLAMA_API_KEY = "fixture-key";
  process.env.OLLAMA_HOST = "http://localhost:11434";
  const wire = t.mock.method(globalThis, "fetch", async (url, init) => {
    assert.equal(String(url), "http://localhost:11434/api/chat");
    assert.equal(new Headers(init.headers).has("Authorization"), false);
    const request = JSON.parse(init.body);
    assert.equal(request.model, "org/fixture:q4:local");
    assert.equal(request.tools[0].function.name, "submit_decision");
    if (request.think) return new Response("unsupported thinking level", {status: 400});
    return Response.json({done: true, message: {tool_calls: [call(decision)]}});
  });
  assert.equal((await reviewAction("/project", "Create notes.txt", "write", args, undefined, "org/fixture:q4:local")).outcome, "allow");
  assert.equal(wire.mock.callCount(), 2);
});
