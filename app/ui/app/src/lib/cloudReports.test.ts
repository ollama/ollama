import { describe, expect, it } from "vitest";
import {
  parseBalance,
  parseUsage,
  estimatedPurchased,
  dollars,
} from "./cloudReports";

const period = { from: "2026-03-01T04:30:00Z", until: "2026-04-01T04:30:00Z" };
const raw = {
  scope: "self",
  range: "7d",
  from: "2026-03-02T00:00:00Z",
  until: "2026-03-09T14:00:00Z",
  totals: {
    request_count: 4,
    usage_usd: 0.00521,
    input_tokens: 56,
    output_tokens: 33,
  },
  buckets: [
    { from: "2026-03-02T00:00:00Z", request_count: 4, usage_usd: 0.00521 },
  ],
};
describe("account credit reports", () => {
  it("separates plan usage and remaining purchased balance from range totals", () => {
    const balance = parseBalance({
      included: { balance_usd: 72.5, allowance_usd: 100, period },
      purchased: { balance_usd: 4.7 },
    });
    expect(balance).toMatchObject({
      spent: 27.5,
      included: 72.5,
      allowance: 100,
      purchased: 4.7,
      until: Date.parse(period.until),
    });
    const usage = parseUsage(raw, "7d");
    expect(usage.totals).toEqual({
      requests: 4,
      amount: 0.00521,
      input: 56,
      output: 33,
    });
    expect(usage.buckets[0].amount).toBeCloseTo(0.00521);
    expect(estimatedPurchased(balance, usage)).toBeNull();
    expect(dollars(usage.totals.amount, true)).toBe("$0.00521");
    expect(dollars(usage.totals.amount)).toBe("<$0.01");
  });
  it("keeps per-model rows and the remainder separate from the totals", () => {
    const usage = parseUsage(
      {
        ...raw,
        totals: {
          ...raw.totals,
          groups: [
            { model: "sample", request_count: 3, usage_usd: 0.005 },
            { model: "missing" },
          ],
          remainder: { request_count: 1, usage_usd: 0.00021 },
        },
      },
      "7d",
    );
    expect(usage.groups).toEqual([
      { name: "sample", requests: 3, amount: 0.005 },
      { name: "Other models", requests: 1, amount: 0.00021 },
    ]);
    expect(usage.totals.requests).toBe(4);
  });
  it("only attributes estimated activity to purchased credits for a fully covered zero-allowance range", () => {
    const balance = parseBalance({
      included: { balance_usd: 0, allowance_usd: 0, period },
    });
    const usage = parseUsage(raw, "7d");
    expect(estimatedPurchased(balance, usage)).toBe(0.00521);
    expect(estimatedPurchased({ ...balance, allowance: 8 }, usage)).toBeNull();
    expect(estimatedPurchased({ ...balance, from: null }, usage)).toBeNull();
    expect(
      estimatedPurchased(balance, { ...usage, from: Date.parse("2026-02-28") }),
    ).toBeNull();
    expect(
      estimatedPurchased(balance, {
        ...usage,
        until: Date.parse("2026-04-02"),
      }),
    ).toBeNull();
  });
  it("keeps missing data unavailable and accepts older plans with counts only", () => {
    const legacy = parseBalance({
      included: {
        session: { remaining_percent: 0 },
        weekly: { remaining_percent: 28, resets_at: "unknown" },
      },
    });
    expect(legacy).toMatchObject({
      spent: null,
      purchased: null,
      session: { remaining: 0 },
      weekly: { remaining: 28, reset: null },
    });
    const usage = parseUsage({ ...raw, totals: { request_count: 0 } }, "7d");
    expect(usage.totals).toEqual({
      requests: 0,
      amount: null,
      input: null,
      output: null,
    });
    expect(dollars(usage.totals.amount)).toBe("Unavailable");
    expect(dollars(0)).toBe("$0.00");
    expect(parseBalance(null).included).toBeNull();
  });
  it("rejects a different scope, period or a malformed response", () => {
    expect(() => parseUsage({ ...raw, scope: "team" }, "7d")).toThrow();
    expect(() => parseUsage(raw, "24h")).toThrow();
    expect(() =>
      parseUsage({ ...raw, totals: { request_count: "7" } }, "7d"),
    ).toThrow();
  });
});
