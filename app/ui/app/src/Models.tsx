import { useState } from "react";
import { Letters, matched } from "./match";
import { useLookUp, useModels } from "./Pickers";
import {
  catalogName,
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
  ]
    .map((m) => ({ ...m, name: catalogName(m.name) }))
    .filter((m) => !m.cloud && !names.has(m.name) && names.add(m.name));
  // Each name can be removed independently. Count the space they share
  // only once, beside the first name still shown.
  const list = [...(here ?? []), ...others].flatMap((m) =>
    [m.name, ...(m.also ?? [])]
      .filter((name) => !gone.includes(name))
      .flatMap((name) => {
        const found =
          matched(name, catalogName(query.trim())) ??
          (answer?.models.some((a) => catalogName(a.name) === name)
            ? new Set<number>()
            : undefined);
        return found ? [{ m: { ...m, name }, found }] : [];
      })
      .map((row, i) => ({ ...row, shared: i > 0 })),
  );
  const note = failed
    ? "Ollama isn't running."
    : !query.trim()
      ? "Downloaded models appear here."
      : asks && !answer
        ? "Looking on ollama.com\u2026"
        : answer?.models.length
          ? "This is a cloud model, so there's nothing to download."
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
        {list.map(({ m, found, shared }) => (
          <Line key={m.name} model={m} found={found} shared={shared} />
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

// Line is one name with a button to remove it or download it.
function Line({
  model: m,
  found,
  shared,
}: {
  model: Model;
  found: Set<number>;
  shared: boolean;
}) {
  const now = useStore((s) => s.pulls[m.name]);
  const download = useDownload(m);
  const going = now && !now.done;
  return (
    <div className="flex h-12 items-center gap-3 border-b border-line text-[14px] last:border-0">
      <span className="min-w-0 flex-1 truncate">
        <Letters name={m.name} found={found} />
      </span>
      <span className="text-muted tabular-nums">
        {going
          ? `${now.total ? Math.floor((100 * (now.completed ?? 0)) / now.total) : 0}%`
          : m.installed
            ? shared
              ? "Shared"
              : gigabytes(m.size)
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
