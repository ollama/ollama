import { useMemo, useRef, useState } from "react";
import {
  FolderIcon,
  PencilIcon,
  PlusIcon,
  TrashIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import { useEditHistory } from "@/hooks/useHistoryView";
import type { ChatInfo } from "@/gotypes";
import { editableChatTitle } from "@/lib/chatHistory";
import {
  type Category,
  type ChatStatus,
  type History,
  unassigned,
} from "@/lib/historyView";
import { PanelDialog } from "../ui/OverlayDialog";
import { CategoryOptions, StatusOptions } from "./HistoryControls";

export function EditChatDialog({
  chat,
  history,
  onClose,
}: {
  chat: ChatInfo;
  history: History;
  onClose: () => void;
}) {
  const initial = history.assignments[chat.id] ?? unassigned;
  const [original] = useState(() => editableChatTitle(chat));
  const [title, setTitle] = useState(original);
  const [status, setStatus] = useState(initial.status);
  const [categoryId, setCategoryId] = useState(initial.categoryId);
  const [name, setName] = useState<string>();
  const input = useRef<HTMLInputElement>(null);
  const save = useEditHistory();
  const valid =
    title.trim() && (name === undefined || name.trim()) && !save.isPending;
  return (
    <PanelDialog title="Edit chat" initialFocus={input} onClose={onClose}>
      {(close) => (
        <form
          className="history-form grid gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (!valid) return;
            save.mutate(
              {
                type: "chat",
                id: chat.id,
                details: {
                  status,
                  title: title === original ? undefined : title.trim(),
                  categoryId: name === undefined ? categoryId : 0,
                  newCategory: name?.trim(),
                },
              },
              { onSuccess: close },
            );
          }}
        >
          <label>
            Chat title
            <input
              ref={input}
              type="text"
              maxLength={256}
              autoComplete="off"
              value={title}
              onFocus={(e) => e.currentTarget.select()}
              onChange={(e) => setTitle(e.target.value)}
            />
          </label>
          <div>
            <label htmlFor="edit-chat-category">
              {name === undefined ? "Category" : "New category"}
            </label>
            <div className="mt-1.5 flex items-center gap-2">
              {name === undefined ? (
                <select
                  id="edit-chat-category"
                  value={categoryId}
                  onChange={(e) => {
                    if (e.target.value === "new") setName("");
                    else setCategoryId(Number(e.target.value));
                  }}
                >
                  <CategoryOptions categories={history.categories} />
                  <option value="new">New category…</option>
                </select>
              ) : (
                <input
                  autoFocus
                  id="edit-chat-category"
                  autoComplete="off"
                  type="text"
                  placeholder="Category name"
                  maxLength={64}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              )}
              <button
                type="button"
                className="panel-icon"
                aria-label={
                  name === undefined
                    ? "Create a category"
                    : "Choose existing category"
                }
                title={
                  name === undefined
                    ? "Create a category"
                    : "Choose existing category"
                }
                onClick={() => setName(name === undefined ? "" : undefined)}
              >
                {name === undefined ? <PlusIcon /> : <XMarkIcon />}
              </button>
            </div>
          </div>
          <label>
            Status
            <select
              value={status}
              onChange={(e) => setStatus(e.target.value as ChatStatus)}
            >
              <StatusOptions />
            </select>
          </label>
          {save.error && (
            <p role="alert" className="text-red-600 dark:text-red-400">
              {save.error.message}
            </p>
          )}
          <div className="mt-1 flex justify-end gap-2">
            <button
              type="button"
              className="rounded-lg px-3 hover:bg-neutral-500/10"
              onClick={close}
            >
              Cancel
            </button>
            <button type="submit" className="history-primary" disabled={!valid}>
              {save.isPending ? "Saving…" : "Save"}
            </button>
          </div>
        </form>
      )}
    </PanelDialog>
  );
}

export function CategoriesDialog({
  history,
  onClose,
}: {
  history: History;
  onClose: () => void;
}) {
  const [editing, setEditing] = useState<Category>();
  const [removing, setRemoving] = useState<Category>();
  const [name, setName] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const save = useEditHistory();
  const counts = useMemo(() => {
    const map = new Map<number, number>();
    for (const entry of Object.values(history.assignments))
      map.set(entry.categoryId, (map.get(entry.categoryId) ?? 0) + 1);
    return map;
  }, [history.assignments]);
  function edit(category?: Category) {
    save.reset();
    setRemoving(undefined);
    setEditing(category);
    setName(category?.name ?? "");
    input.current?.focus();
    input.current?.select();
  }
  return (
    <PanelDialog title="Categories" initialFocus={input} onClose={onClose}>
      {(close) => (
        <>
          <form
            className="history-form flex items-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (!name.trim() || save.isPending) return;
              save.mutate(
                { type: "category", name: name.trim(), id: editing?.id },
                { onSuccess: () => edit() },
              );
            }}
          >
            <label className="min-w-0 flex-1">
              {editing ? "Rename category" : "New category"}
              <input
                type="text"
                ref={input}
                maxLength={64}
                autoComplete="off"
                value={name}
                placeholder="Category name"
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            {editing && (
              <button
                className="panel-icon mb-0.5"
                type="button"
                disabled={save.isPending}
                aria-label="Cancel rename"
                onClick={() => edit()}
              >
                <XMarkIcon />
              </button>
            )}
            <button
              type="submit"
              className="history-primary"
              disabled={!name.trim() || save.isPending}
            >
              {editing ? "Save" : "Create"}
            </button>
          </form>
          {save.error && (
            <p role="alert" className="mt-3 text-red-600 dark:text-red-400">
              {save.error.message}
            </p>
          )}
          <div className="mt-4 max-h-[43vh] overflow-y-auto divide-y divide-neutral-500/15">
            {!history.categories.length && (
              <p className="py-2 text-[13px] text-neutral-500 dark:text-neutral-400">
                Create a category, then choose it from the chat title or its
                menu.
              </p>
            )}
            {history.categories.map((c) => (
              <div key={c.id} className="py-1">
                <div className="flex items-center gap-1">
                  <FolderIcon className="size-4 shrink-0 text-neutral-500 dark:text-neutral-400" />
                  <span title={c.name} className="ml-1 min-w-0 flex-1 truncate">
                    {c.name}
                  </span>
                  <span className="mr-1 text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
                    {counts.get(c.id) ?? 0}
                  </span>
                  <button
                    className="panel-icon"
                    disabled={save.isPending}
                    onClick={() => edit(c)}
                    title="Rename category"
                    aria-label={`Rename ${c.name}`}
                  >
                    <PencilIcon />
                  </button>
                  <button
                    className="panel-icon text-red-600 dark:text-red-400"
                    disabled={save.isPending}
                    onClick={() => {
                      save.reset();
                      setRemoving(c);
                    }}
                    title="Delete category"
                    aria-label={`Delete ${c.name}`}
                  >
                    <TrashIcon />
                  </button>
                </div>
                {removing?.id === c.id && (
                  <div className="mt-1 mb-2 rounded-lg bg-neutral-500/10 p-3 text-[13px]">
                    <p>
                      Delete this category? Its chats will move to Uncategorized
                      and keep their status.
                    </p>
                    <div className="flex justify-end gap-2 pt-2">
                      <button
                        disabled={save.isPending}
                        className="rounded-md px-2 py-1 hover:bg-neutral-500/10"
                        onClick={() => setRemoving(undefined)}
                      >
                        Cancel
                      </button>
                      <button
                        disabled={save.isPending}
                        className="rounded-md bg-red-600 px-2 py-1 text-white hover:bg-red-700"
                        onClick={() =>
                          save.mutate(
                            { type: "remove", id: c.id },
                            {
                              onSuccess: () => {
                                setRemoving(undefined);
                                if (editing?.id === c.id) edit();
                              },
                            },
                          )
                        }
                      >
                        Delete category
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="mt-4 flex justify-end">
            <button
              type="button"
              className="rounded-lg px-3 py-1.5 hover:bg-neutral-500/10"
              onClick={close}
            >
              Done
            </button>
          </div>
        </>
      )}
    </PanelDialog>
  );
}
