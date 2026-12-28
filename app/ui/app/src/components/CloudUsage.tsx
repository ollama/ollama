import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowPathIcon } from "@heroicons/react/24/outline";
import { getCloudBalance, getCloudUsage } from "@/api";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { useUser } from "@/hooks/useUser";
import {
  dollars,
  estimatedPurchased,
  type Balance,
  type Usage,
  type UsageRange,
} from "@/lib/cloudReports";
import { PanelDialog } from "./ui/OverlayDialog";

const date = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
});
const count = new Intl.NumberFormat();
const reportOptions = {
  staleTime: 60_000,
  refetchOnWindowFocus: false,
  refetchOnReconnect: false,
  retry: false,
} as const;

// Only active in the account menu, usage panel or a cloud sharing review.
function useBalance() {
  const { user, isAuthenticated } = useUser();
  const { isKnown, cloudDisabled } = useCloudStatus();
  const enabled = isAuthenticated && isKnown && !cloudDisabled;
  const balance = useQuery({
    ...reportOptions,
    queryKey: ["cloud-balance", user?.name],
    queryFn: ({ signal }) => getCloudBalance(signal),
    enabled,
  });
  return { balance, user, enabled };
}

function Allowance({
  label,
  fraction,
  detail,
  reset,
}: {
  label: string;
  fraction: number | null;
  detail: string;
  reset?: number | null;
}) {
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1">
        <span>{label}</span>
        <span className="font-medium tabular-nums text-neutral-900 dark:text-neutral-100">
          {detail}
        </span>
      </div>
      {fraction !== null && (
        <progress
          aria-label={label + " used"}
          className="context-progress mt-2 block h-1.5 w-full"
          max="1"
          value={fraction}
        />
      )}
      {reset != null && (
        <div className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
          Resets {date.format(reset)}
        </div>
      )}
    </div>
  );
}

function CreditSummary({
  data,
  full = false,
}: {
  data: Balance;
  full?: boolean;
}) {
  const { allowance, included, spent, session, weekly, purchased } = data;
  return (
    <div className="space-y-2.5">
      {session || weekly ? (
        [session, weekly].map(
          (limit, i) =>
            limit && (
              <Allowance
                key={i}
                label={i === 0 ? "Session" : "Weekly"}
                fraction={1 - limit.remaining / 100}
                detail={Number((100 - limit.remaining).toFixed(1)) + "% used"}
                reset={full ? limit.reset : null}
              />
            ),
        )
      ) : (
        <Allowance
          label="Included"
          fraction={spent !== null && allowance ? spent / allowance : null}
          detail={
            spent !== null
              ? `${dollars(spent)} of ${dollars(allowance)} used`
              : included === null
                ? "Unavailable"
                : allowance === 0 && included === 0
                  ? "None this period"
                  : dollars(included) + " left"
          }
          reset={full && allowance ? data.until : null}
        />
      )}
      {full && spent !== null && (
        <div className="text-xs">
          {dollars(included)} of included credit left
        </div>
      )}
      <Allowance
        label="Purchased"
        fraction={null}
        detail={
          purchased === null ? "Unavailable" : dollars(purchased) + " left"
        }
      />
    </div>
  );
}

export function CloudUsage({ review = false }: { review?: boolean }) {
  const { balance, enabled } = useBalance();
  if (!enabled) return null;
  if (!review)
    return (
      <div
        role="status"
        className="mt-3 text-xs leading-4 text-neutral-600 dark:text-neutral-300"
      >
        {balance.isLoading ? (
          "Checking credits…"
        ) : balance.data && !balance.isError ? (
          <CreditSummary data={balance.data} />
        ) : (
          "Credit balances unavailable"
        )}
      </div>
    );

  const credit = balance.isError ? null : balance.data?.included;
  const warning = !balance.isLoading && (credit == null || credit === 0);
  return (
    <p
      role="status"
      className={`mt-1 text-xs leading-4 ${warning ? "text-amber-700 dark:text-amber-400" : "text-neutral-500 dark:text-neutral-400"}`}
    >
      {balance.isLoading
        ? "Checking included credit…"
        : credit === 0
          ? "No included credit remaining"
          : credit == null
            ? "Included credit unavailable"
            : dollars(credit) + " in included credit"}
      {warning && ". Sending may use purchased credits."}
    </p>
  );
}

function Activity({ usage, balance }: { usage: Usage; balance?: Balance }) {
  const [selected, setSelected] = useState<number>();
  const { totals, buckets } = usage;
  const money =
    totals.amount !== null && buckets.every((b) => b.amount !== null);
  const values = buckets.map((b) => (money ? b.amount! : b.requests));
  const max = Math.max(...values, 0);
  const paid = estimatedPurchased(balance, usage);
  const bucket = selected != null ? buckets[selected] : undefined;
  const metrics = [
    ["Requests", totals.requests],
    ["Input tokens", totals.input],
    ["Output tokens", totals.output],
  ] as const;
  return (
    <div className="mt-4">
      {totals.amount !== null && (
        <div className="flex flex-wrap items-baseline justify-between gap-1">
          <span className="text-sm">Total usage value</span>
          <strong className="text-xl font-semibold tabular-nums">
            {dollars(totals.amount, true)}
          </strong>
        </div>
      )}
      {!!buckets.length && max > 0 && (
        <figure className="mt-3">
          <div
            className="usage-bars flex h-[72px] items-end gap-1 rounded outline-offset-2 focus-visible:outline-blue-500"
            role="slider"
            aria-label="Inspect usage over time"
            tabIndex={0}
            aria-valuemin={1}
            aria-valuemax={buckets.length}
            aria-valuenow={
              selected === undefined
                ? buckets.length
                : Math.min(selected + 1, buckets.length)
            }
            aria-valuetext={
              bucket
                ? date.format(bucket.from) +
                  " · " +
                  (money
                    ? dollars(bucket.amount, true)
                    : count.format(bucket.requests) + " requests")
                : "Latest activity"
            }
            onFocus={() => setSelected(buckets.length - 1)}
            onBlur={() => setSelected(undefined)}
            onPointerLeave={(e) => {
              if (e.currentTarget !== document.activeElement)
                setSelected(undefined);
            }}
            onKeyDown={(e) => {
              const i = selected ?? buckets.length - 1;
              const next: Record<string, number> = {
                ArrowLeft: i - 1,
                ArrowRight: i + 1,
                ArrowUp: i + 1,
                ArrowDown: i - 1,
                Home: 0,
                End: buckets.length - 1,
              };
              if (!(e.key in next)) return;
              e.preventDefault();
              setSelected(
                Math.min(buckets.length - 1, Math.max(0, next[e.key])),
              );
            }}
          >
            {values.map((n, i) => (
              <div
                key={i}
                className="flex h-full flex-1 items-end"
                onPointerEnter={() => setSelected(i)}
                onClick={() => setSelected(i)}
              >
                <div
                  className={`w-full rounded-t-sm ${!n ? "bg-neutral-500/25" : bucket && i !== selected ? "bg-blue-500/35" : "bg-blue-500"}`}
                  style={{ height: Math.max(n ? 4 : 2, (n / max) * 100) + "%" }}
                />
              </div>
            ))}
          </div>
          <figcaption className="mt-1 flex justify-between text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
            {bucket ? (
              <>
                <span>{date.format(bucket.from)}</span>
                <span>
                  {count.format(bucket.requests)}{" "}
                  {bucket.requests === 1 ? "request" : "requests"}
                  {money && " · " + dollars(bucket.amount, true)}
                </span>
              </>
            ) : (
              <>
                <span>{date.format(buckets[0].from)}</span>
                <span>Now</span>
              </>
            )}
          </figcaption>
        </figure>
      )}
      <dl className="mt-4 flex flex-wrap justify-between gap-3">
        {metrics.map(
          ([label, amount]) =>
            amount !== null && (
              <div key={label}>
                <dt className="text-xs text-neutral-500 dark:text-neutral-400">
                  {label}
                </dt>
                <dd className="mt-0.5 font-medium tabular-nums">
                  {count.format(amount)}
                </dd>
              </div>
            ),
        )}
      </dl>
      {usage.groups.length > 0 && (
        <details
          className="mt-4 border-t border-neutral-500/20 pt-3"
          onToggle={(event) => {
            if (event.currentTarget.open)
              event.currentTarget.scrollIntoView({ block: "nearest" });
          }}
        >
          <summary className="cursor-pointer rounded text-[13px] font-medium focus-visible:outline-blue-500">
            Usage by model
          </summary>
          <table className="mt-2 w-full table-fixed text-left text-xs tabular-nums">
            <thead className="text-neutral-500 dark:text-neutral-400">
              <tr>
                <th scope="col" className="py-1 font-normal">
                  Model
                </th>
                <th scope="col" className="w-20 py-1 text-right font-normal">
                  Requests
                </th>
                {totals.amount !== null && (
                  <th scope="col" className="w-24 py-1 text-right font-normal">
                    Value
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {usage.groups.map((group, i) => (
                <tr key={i}>
                  <th
                    scope="row"
                    title={group.name}
                    className="truncate py-1 pr-1 font-normal"
                  >
                    {group.name}
                  </th>
                  <td className="py-1 text-right">
                    {count.format(group.requests)}
                  </td>
                  {totals.amount !== null && (
                    <td className="py-1 text-right">
                      {dollars(group.amount, true)}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <p className="mt-4 text-xs leading-5 text-neutral-500 dark:text-neutral-400">
        {totals.amount === null
          ? "Ollama only reports request counts for this period."
          : paid !== null
            ? "An estimated " +
              dollars(paid, true) +
              " came from purchased credits. This period has no included allowance."
            : "Ollama reports usage across included and purchased credits together."}{" "}
        Recent requests may take time to appear.
      </p>
    </div>
  );
}

export function CloudUsageDialog({ onClose }: { onClose: () => void }) {
  const { balance, user, enabled } = useBalance();
  const [range, setRange] = useState<UsageRange>("7d");
  const usage = useQuery({
    ...reportOptions,
    queryKey: ["cloud-usage", user?.name, range],
    queryFn: ({ signal }) => getCloudUsage(range, signal),
    enabled,
  });
  const busy = usage.isFetching || balance.isFetching;
  return (
    <PanelDialog
      title="Cloud usage"
      onClose={onClose}
      actions={
        enabled && (
          <button
            className="panel-icon text-neutral-500 dark:text-neutral-400"
            disabled={busy}
            onClick={() => {
              void balance.refetch();
              void usage.refetch();
            }}
            aria-label="Refresh usage"
            title="Refresh usage"
          >
            <ArrowPathIcon className={busy ? "opacity-40" : ""} />
          </button>
        )
      }
    >
      {() =>
        !enabled ? (
          <p>Cloud usage unavailable.</p>
        ) : (
          <>
            <h3 className="mb-3 font-medium capitalize">
              {user?.plan ? user.plan + " plan" : "Credits"}
            </h3>
            <div className="text-neutral-600 dark:text-neutral-300">
              {balance.isLoading ? (
                "Checking credit balances…"
              ) : balance.isError || !balance.data ? (
                <p role="alert">Couldn’t load credit balances.</p>
              ) : (
                <CreditSummary full data={balance.data} />
              )}
            </div>
            <div className="mt-5 flex items-center justify-between border-t border-neutral-200 pt-4 dark:border-white/10">
              <h3 className="font-medium">Your activity</h3>
              <div
                role="group"
                aria-label="Usage period"
                className="flex rounded-lg bg-neutral-500/10 p-0.5"
              >
                {(["24h", "7d", "30d"] as const).map((period) => (
                  <button
                    key={period}
                    className="min-w-11 rounded-md px-2.5 py-1 text-xs aria-pressed:bg-white aria-pressed:shadow-sm dark:aria-pressed:bg-neutral-600"
                    aria-pressed={range === period}
                    onClick={() => setRange(period)}
                  >
                    {period}
                  </button>
                ))}
              </div>
            </div>
            {usage.isLoading ? (
              <p role="status" className="mt-5 min-h-32">
                Loading usage…
              </p>
            ) : usage.isError || !usage.data ? (
              <p role="alert" className="mt-5">
                {usage.error?.message || "Usage unavailable."}
              </p>
            ) : (
              <Activity
                key={range}
                usage={usage.data}
                balance={balance.isError ? undefined : balance.data}
              />
            )}
          </>
        )
      }
    </PanelDialog>
  );
}
