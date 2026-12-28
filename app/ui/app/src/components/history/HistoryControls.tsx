import {
  Menu,
  MenuButton,
  MenuItem,
  MenuItems,
  Popover,
  PopoverButton,
  PopoverPanel,
} from "@headlessui/react";
import {
  CheckIcon,
  ChevronDownIcon,
  FolderPlusIcon,
  FunnelIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import {
  activeFilterLabels,
  groupLabels,
  statusLabels,
  type Category,
  type GroupBy,
  type ChatStatus,
} from "@/lib/historyView";
import type { HistoryController } from "@/hooks/useHistoryView";

export function CategoryOptions({ categories }: { categories: Category[] }) {
  return (
    <>
      <option value="0">Uncategorized</option>
      {categories.map((c) => (
        <option key={c.id} value={c.id}>
          {c.name}
        </option>
      ))}
    </>
  );
}

export function StatusOptions() {
  return (
    <>
      {Object.entries(statusLabels).map(([key, label]) => (
        <option key={key} value={key}>
          {label}
        </option>
      ))}
    </>
  );
}

export function HistoryControls({
  history,
  onManage,
}: {
  history: HistoryController;
  onManage: () => void;
}) {
  const { data, names, filters, setFilters, update, error, retry, ready } =
    history;
  const filterText = activeFilterLabels(filters, names);
  return (
    <div className="shrink-0 mx-3 mb-1 text-[13px] text-neutral-600 dark:text-neutral-400">
      <div className="flex items-center gap-0.5">
        <Menu>
          <MenuButton
            disabled={!ready}
            aria-label={`Group chats by ${groupLabels[data.groupBy]}`}
            title="Group chats"
            className="flex min-w-0 items-center gap-1 rounded-lg pl-2.5 pr-1.5 h-8 font-medium hover:bg-neutral-500/10 data-open:bg-neutral-500/15 text-neutral-800 dark:text-neutral-200"
          >
            <span className="truncate">{groupLabels[data.groupBy]}</span>
            <ChevronDownIcon className="size-3.5 shrink-0 text-neutral-500" />
          </MenuButton>
          <MenuItems
            transition
            modal={false}
            anchor="bottom start"
            className="action-menu w-48 [--anchor-gap:4px]"
          >
            <div className="px-2.5 py-1 text-xs text-neutral-500 dark:text-neutral-400">
              Group chats by
            </div>
            {(Object.keys(groupLabels) as GroupBy[]).map((key) => (
              <MenuItem key={key}>
                <button
                  aria-pressed={data.groupBy === key}
                  onClick={() => update({ groupBy: key })}
                >
                  {groupLabels[key]}
                  {data.groupBy === key && <CheckIcon className="ml-auto" />}
                </button>
              </MenuItem>
            ))}
          </MenuItems>
        </Menu>
        <div className="flex-1" />
        <button
          disabled={!ready}
          className="panel-icon"
          onClick={onManage}
          title="Manage categories"
          aria-label="Manage categories"
        >
          <FolderPlusIcon />
        </button>
        <Popover>
          <PopoverButton
            disabled={!ready}
            className="panel-icon"
            aria-label="Filter chats"
            title="Filter chats"
            data-active={!!filterText}
          >
            <FunnelIcon />
          </PopoverButton>
          <PopoverPanel
            transition
            anchor="bottom start"
            className="action-menu history-form w-64 !p-3 [--anchor-gap:4px]"
          >
            {({ close }) => (
              <div className="grid gap-3">
                <label>
                  Category
                  <select
                    value={filters.categoryId ?? "all"}
                    onChange={(e) =>
                      setFilters({
                        ...filters,
                        categoryId:
                          e.target.value === "all"
                            ? undefined
                            : Number(e.target.value),
                      })
                    }
                  >
                    <option value="all">All categories</option>
                    <CategoryOptions categories={data.categories} />
                  </select>
                </label>
                <label>
                  Status
                  <select
                    value={filters.status ?? "all"}
                    onChange={(e) =>
                      setFilters({
                        ...filters,
                        status:
                          e.target.value === "all"
                            ? undefined
                            : (e.target.value as ChatStatus),
                      })
                    }
                  >
                    <option value="all">All statuses</option>
                    <StatusOptions />
                  </select>
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={!!filters.favorites}
                    onChange={(e) =>
                      setFilters({ ...filters, favorites: e.target.checked })
                    }
                  />{" "}
                  Favorites only
                </label>
                <div className="flex justify-between border-t border-neutral-500/20 pt-2">
                  <button
                    className="!w-auto disabled:opacity-40 hover:bg-neutral-500/10"
                    disabled={!filterText}
                    onClick={() => setFilters({})}
                  >
                    Clear filters
                  </button>
                  <button
                    className="!w-auto font-medium text-blue-600 dark:text-blue-400 hover:bg-neutral-500/10"
                    onClick={() => close()}
                  >
                    Done
                  </button>
                </div>
              </div>
            )}
          </PopoverPanel>
        </Popover>
      </div>
      {filterText && (
        <button
          className="mt-1 flex w-full items-center gap-1 rounded-lg bg-blue-500/10 px-2.5 py-1.5 text-xs text-blue-700 dark:text-blue-300"
          title={`Clear filters · ${filterText}`}
          aria-label={`Clear filters · ${filterText}`}
          onClick={() => setFilters({})}
        >
          <span className="truncate">{filterText}</span>
          <XMarkIcon className="size-3.5 shrink-0 ml-auto" />
        </button>
      )}
      {error && (
        <button
          className="px-2.5 py-1 text-xs text-red-600 dark:text-red-400"
          onClick={retry}
        >
          Couldn’t {ready ? "save" : "load"} sidebar settings. Retry
        </button>
      )}
    </div>
  );
}
