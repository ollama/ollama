import { useState } from "react";
import { Letters, matched } from "./match";
import { useLookUp, useModels } from "./Pickers";
import {
  gigabytes,
  pull,
  removeModel,
  useDownload,
  useKept,
  useStore,
} from "./store";
import type { Model } from "./types";
import { Icon, IconButton, Page, Pill, isCloud } from "./ui";

// Models is the page of the models downloaded to this computer, with the room
// each takes. Its search finds others to download, by name on ollama.com too.
// One to use is picked under the message box, where those in the cloud are.
export function Models() {
  const [here, failed] = useKept("here");
  const gone = useStore((s) => s.removing);
  const pulls = useStore((s) => s.pulls);
  const offered = useModels();
  const [query, setQuery] = useState("");
  const { asks, answer } = useLookUp(query);

  const names = new Set(
    (here ?? []).flatMap((m) => [m.name, ...(m.also ?? [])]),
  );
  // What's downloading is there too, and as they search, what could be.
  const going: Model[] = Object.values(pulls)
    .filter((p) => !p.done)
    .map(({ model: name }) => ({
      name,
      label: name,
      cloud: isCloud(name),
      installed: false,
    }));
  const others = [
    ...going,
    ...(query.trim() ? [...offered, ...(answer?.models ?? [])] : []),
  ].filter((m) => !m.cloud && !names.has(m.name) && names.add(m.name));
  const list = [
    ...(here ?? []).filter((m) => !gone.includes(m.name)),
    ...others,
  ]
    .map((m) => ({
      m,
      found:
        matched([m.name, ...(m.also ?? [])].join(" "), query) ??
        (answer?.models.some((a) => a.name === m.name)
          ? new Set<number>()
          : undefined),
    }))
    .filter(({ found }) => found);
  const note = failed
    ? "Couldn't reach Ollama. Is it running?"
    : !query.trim()
      ? "Models you download show here."
      : asks && !answer
        ? "Looking on ollama.com\u2026"
        : answer?.models.length
          ? "That one runs in the cloud, so there's nothing to download."
          : (answer?.failed ?? "Nothing found");

  return (
    <Page>
      <div
        data-beside
        className="mx-auto flex max-w-[760px] flex-col px-10 pt-[calc(var(--bar)+26px)] pb-10"
      >
        <h1 className="m-0 text-[28px] font-semibold">Models</h1>
        <label className="mt-6 mb-3 flex h-[38px] items-center gap-2.5 rounded-full border border-line2 px-4 text-muted">
          <Icon name="magnifyingglass" size={13.5} />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Find or add a model"
            aria-label="Find or add a model"
            autoComplete="off"
            spellCheck={false}
            className="min-w-0 flex-1 bg-transparent text-[14px] text-ink outline-none placeholder:text-muted [&::-webkit-search-cancel-button]:appearance-none"
          />
        </label>
        {list.map(({ m, found }) => (
          <Line key={m.name} model={m} found={found!} />
        ))}
        {(here || failed) && !list.length && (
          <p className="m-0 mt-3 text-[14px] text-muted first-letter:uppercase">
            {note}
          </p>
        )}
      </div>
    </Page>
  );
}

// Line is one model: its names, its size, and a button to remove it or to
// download it.
function Line({ model: m, found }: { model: Model; found: Set<number> }) {
  const now = useStore((s) => s.pulls[m.name]);
  const download = useDownload(m);
  const going = now && !now.done;
  const letters = new Set([...found].filter((i) => i < m.name.length));
  return (
    <div className="flex h-12 items-center gap-3 border-b border-line text-[14px] last:border-0">
      <span className="min-w-0 flex-1 truncate">
        <Letters name={m.name} found={letters} />
        {m.also && (
          <span className="ml-2 text-muted">also {m.also.join(", ")}</span>
        )}
      </span>
      <span className="text-muted tabular-nums">
        {going
          ? `${now.total ? Math.floor((100 * (now.completed ?? 0)) / now.total) : 0}%`
          : m.installed
            ? gigabytes(m.size)
            : download}
      </span>
      {m.installed ? (
        <IconButton
          icon="xmark"
          label={`Remove ${m.name}`}
          size={11}
          onClick={() => removeModel(m)}
          className="-mr-2 !text-muted hover:!text-ink"
        />
      ) : (
        <Pill onClick={() => pull(m.name)} disabled={!!going}>
          {going ? "Downloading" : "Download"}
        </Pill>
      )}
    </div>
  );
}
