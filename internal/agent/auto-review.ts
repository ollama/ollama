import {readFileSync} from "node:fs";
import type {ExtensionContext} from "@earendil-works/pi-coding-agent";

const contract = JSON.parse(readFileSync(new URL("./review-contract.json", import.meta.url), "utf8"));
export const defaultCloudReviewer: string = contract.model;
export const reviewers: {id: string; label: string}[] = contract.models;

type ReviewTarget = Pick<NonNullable<ExtensionContext["model"]>, "provider" | "id" | "name" | "contextWindow">;

export function inCloud(model: ReviewTarget): boolean {
  return model.id.endsWith(":cloud") || model.name.startsWith("Cloud ·") || model.name.startsWith("Cloud via server ·");
}

const minContext = 128 * 1024;
const localName = (id: string) => id.replace(/:local$/i, "").replace(/:latest$/, "");
type Runner = {name: string; context_length?: number; expires_at?: string};

async function readAllocation(name: string, signal?: AbortSignal) {
  try {
    const timeout = AbortSignal.timeout(3000);
    const response = await fetch(new URL("/api/ps", process.env.OLLAMA_HOST), {
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout, redirect: "error",
    });
    if (!response.ok) return;
    const {models} = await response.json();
    const matching: Runner[] = models.filter((m: Runner) => localName(m.name) === name);
    if (!matching.length) return; // A cold model may load on the first prompt.
    const eligible = matching.every(m => Number.isSafeInteger(m.context_length) && Number(m.context_length) >= minContext);
    const expiresAt = Math.min(...matching.map(m => {
      const reported = Date.parse(m.expires_at ?? "");
      // Bound reuse when an older server omits the keep-alive deadline.
      return Number.isFinite(reported) ? reported : Date.now() + 5 * 60_000;
    }));
    return {eligible, expiresAt};
  } catch {
    return;
  }
}

export function localAllocationCheck() {
  type Entry = {name: string; expiresAt: number; eligible: Promise<boolean>};
  let current: Entry | undefined;
  return (name: string, signal?: AbortSignal) => {
    if (current?.name === name && Date.now() < current.expiresAt) return current.eligible;
    const entry: Entry = {
      name,
      expiresAt: Infinity,
      eligible: readAllocation(name, signal).then(allocation => {
        entry.expiresAt = allocation?.expiresAt ?? 0;
        return allocation?.eligible ?? false;
      }),
    };
    current = entry;
    return entry.eligible;
  };
}

export async function reviewerFor(model: ReviewTarget | undefined, cloudOverride: string | undefined,
  cloudEnabled: boolean, signal?: AbortSignal, check = localAllocationCheck()): Promise<string | undefined> {
  if (model?.provider !== "ollama") return;
  if (inCloud(model)) return cloudEnabled ? cloudOverride || defaultCloudReviewer : undefined;
  if ((cloudOverride && !cloudEnabled) || !(model.contextWindow >= minContext)) return;
  const name = localName(model.id);
  if (await check(name, signal)) return cloudOverride || name + ":local";
}

export function approvalStatus(mode: "ask" | "auto" | "full" | "off", hasReviewer: boolean): string {
  if (mode === "off") return "Tools off";
  return "Approval: " + (mode === "auto" && !hasReviewer ? "ask" : mode);
}

const decisionTool = contract.decisionTool;
const riskLevels: string[] = decisionTool.function.parameters.properties.risk_level.enum;
const authorizationLevels: string[] = decisionTool.function.parameters.properties.user_authorization.enum;

type Decision = {outcome: "allow" | "deny"; risk_level: string; user_authorization?: string; rationale: string};

function parseDecision(message: {tool_calls?: {function: {name: string; arguments: unknown}}[]; content?: string}): Decision {
  const calls = message.tool_calls?.filter(call => call.function.name === "submit_decision") ?? [];
  if (calls.length > 1) throw new Error("The reviewer submitted multiple decisions.");
  const decision = calls.length ? calls[0].function.arguments : JSON.parse(message.content ?? "");
  if (!decision || typeof decision !== "object" || Array.isArray(decision)) throw new Error("Invalid review decision.");
  const keys = Object.keys(decision);
  if (!calls.length && keys.length === 1 && decision.outcome === "allow") {
    return {outcome: "allow", risk_level: "", rationale: "compact allow"};
  }
  if (keys.length !== 4 || !riskLevels.includes(decision.risk_level) ||
      !authorizationLevels.includes(decision.user_authorization) ||
      !["allow", "deny"].includes(decision.outcome) || typeof decision.rationale !== "string" || !decision.rationale.trim()) {
    throw new Error("Invalid review decision.");
  }
  return {...decision, outcome: decision.risk_level === "critical" ? "deny" : decision.outcome};
}

function bounded(text: string, limit: number) {
  const chars = Array.from(text);
  return chars.length <= limit ? text : chars.slice(0, limit).join("") + "…";
}

const withoutLowThinking = new Set<string>();

export async function reviewAction(cwd: string, task: string, name: string, input: object, runSignal: AbortSignal | undefined, reviewModel: string): Promise<Decision> {
  const local = reviewModel.endsWith(":local");
  if (!local && !reviewers.some(option => option.id === reviewModel)) throw new Error("Unsupported Auto reviewer.");
  const userTask = task.trim();
  const content = (userTask ? "The user's request:\n" + bounded(userTask, 2000) + "\n\n" : "") +
    "Pending actions:\n\n1. " + name + " " + JSON.stringify(input) +
    "\n\nReview the pending actions and call submit_decision exactly once with your final decision.";
  const key = process.env.OLLAMA_API_KEY?.trim();
  const direct = !local && Boolean(key && key !== "ollama");
  const url = new URL("/api/chat", direct ? "https://ollama.com" : process.env.OLLAMA_HOST);
  const deadline = AbortSignal.timeout(120000);
  const signal = runSignal ? AbortSignal.any([deadline, runSignal]) : deadline;
  const headers: Record<string, string> = {"Content-Type": "application/json"};
  if (direct) headers.Authorization = "Bearer " + key;
  const request = {
    model: local || direct ? reviewModel : reviewModel + ":cloud",
    messages: [{role: "system", content: contract.prompt.replace("{{cwd}}", () => cwd)}, {role: "user", content}],
    // A verdict must cover the whole action. Reject an over-context request.
    tools: [decisionTool], stream: false, truncate: false, shift: false,
  };
  const grade = (low: boolean) => fetch(url, {
    method: "POST", headers, signal, redirect: "error",
    body: JSON.stringify(low ? {...request, think: "low"} : request),
  });
  const low = !withoutLowThinking.has(reviewModel);
  let response = await grade(low);
  if (low && response.status === 400 && /think/i.test(await response.text())) {
    withoutLowThinking.add(reviewModel);
    response = await grade(false);
  }
  if (!response.ok) throw new Error("Reviewer returned HTTP " + response.status + ".");
  const result = await response.json();
  if (result.done !== true || !result.message) throw new Error("Reviewer returned no final decision.");
  return parseDecision(result.message);
}
