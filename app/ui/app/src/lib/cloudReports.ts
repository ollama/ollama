export type UsageRange = "24h" | "7d" | "30d";

function value(raw: unknown) {
  return typeof raw === "number" && Number.isFinite(raw)
    ? Math.max(0, raw)
    : null;
}

function time(raw: unknown) {
  const timestamp = typeof raw === "string" ? Date.parse(raw) : NaN;
  return Number.isFinite(timestamp) ? timestamp : null;
}
function record(raw: unknown) {
  return (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
}

function legacyLimit(raw: unknown) {
  const row = record(raw);
  const remaining = value(row.remaining_percent);
  return remaining == null || remaining > 100
    ? undefined
    : { remaining, reset: time(row.resets_at) };
}

export function parseBalance(raw: unknown) {
  const json = record(raw);
  const included = record(json.included);
  const period = record(included.period);
  const allowance = value(included.allowance_usd);
  const balance = value(included.balance_usd);
  const spent =
    balance !== null &&
    allowance !== null &&
    allowance > 0 &&
    balance <= allowance
      ? Math.max(0, allowance - balance)
      : null;
  return {
    included: balance,
    allowance,
    spent,
    purchased: value(record(json.purchased).balance_usd),
    from: time(period.from),
    until: time(period.until),
    session: legacyLimit(included.session),
    weekly: legacyLimit(included.weekly),
  };
}
export type Balance = ReturnType<typeof parseBalance>;

function metrics(raw: unknown) {
  const data = record(raw);
  return {
    requests: value(data.request_count),
    amount: value(data.usage_usd),
    input: value(data.input_tokens),
    output: value(data.output_tokens),
  };
}

export function parseUsage(raw: unknown, range: UsageRange) {
  const data = record(raw);
  const source = record(data.totals);
  const totals = metrics(source);
  if (data.range !== range || data.scope !== "self" || totals.requests === null)
    throw new Error("Usage is unavailable for this period.");
  const groups = (Array.isArray(source.groups) ? source.groups : []).flatMap(
    (raw) => {
      const name = record(raw).model;
      const row = metrics(raw);
      return typeof name === "string" && name && row.requests != null
        ? [{ name, requests: row.requests, amount: row.amount }]
        : [];
    },
  );
  const rest = metrics(source.remainder);
  if (rest.requests)
    groups.push({
      name: "Other models",
      requests: rest.requests,
      amount: rest.amount,
    });
  const buckets = (Array.isArray(data.buckets) ? data.buckets : []).flatMap(
    (raw) => {
      const from = time(record(raw).from);
      const row = metrics(raw);
      return from == null || row.requests == null
        ? []
        : [{ from, ...row, requests: row.requests }];
    },
  );
  return {
    range,
    from: time(data.from),
    until: time(data.until),
    totals,
    groups,
    buckets,
  };
}
export type Usage = ReturnType<typeof parseUsage>;

// A usage report combines both sources and its dates rarely match a billing
// cycle. Only estimate purchased usage for a full range with no allowance.
export function estimatedPurchased(balance: Balance | undefined, usage: Usage) {
  if (
    !balance ||
    balance.allowance !== 0 ||
    balance.included !== 0 ||
    balance.from === null ||
    balance.until === null ||
    usage.from === null ||
    usage.until === null ||
    usage.from < balance.from ||
    usage.until > balance.until ||
    usage.until <= usage.from
  )
    return null;
  return usage.totals.amount;
}

const money = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});
const precise = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 5,
});
export function dollars(n: number | null, detail = false) {
  if (n === null) return "Unavailable";
  const minimum = detail ? 0.00001 : 0.01;
  if (n > 0 && n < minimum) return detail ? "<$0.00001" : "<$0.01";
  return (detail ? precise : money).format(n);
}
