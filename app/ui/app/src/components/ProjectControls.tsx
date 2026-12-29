import { Transition } from "@headlessui/react";
import { useState } from "react";
import { CloudUsage } from "./CloudUsage";
import { Confirmation } from "./ui/confirmation";
import {
  ChevronDownIcon,
  CloudIcon,
  DocumentIcon,
  FolderIcon,
  FolderOpenIcon,
  LockClosedIcon,
  PencilSquareIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import type { ProjectAccess, EditReview } from "@/api";
import { useComposerMenu } from "@/hooks/useComposerMenu";
import { useProject } from "@/hooks/useProject";

export function ProjectControls({
  chatId,
  disabled,
  listingOnly,
  remote,
  shared,
  onReturn,
}: {
  chatId: string;
  disabled: boolean;
  listingOnly: boolean;
  remote: boolean;
  shared: boolean;
  onReturn: () => void;
}) {
  const { project, updateProject, disconnect } = useProject(chatId);
  const { dropdownRef, isOpen, setIsOpen, menuProps } = useComposerMenu();
  const [choosing, setChoosing] = useState(false);
  const [error, setError] = useState("");
  if (!project) return null;
  const choose = async () => {
    setIsOpen(false);
    setError("");
    if (!window.webview?.selectWorkingDirectory) {
      setError("Open the desktop app to choose a project folder.");
      return;
    }
    setChoosing(true);
    try {
      const selected = await window.webview.selectWorkingDirectory();
      if (selected)
        updateProject({
          ...selected,
          allowEdits: false,
          sharedModel: undefined,
        });
    } catch {
      setError(
        "Couldn’t open that folder. Check its permissions and try again.",
      );
    } finally {
      setChoosing(false);
      onReturn();
    }
  };
  const showPreview = async () => {
    if (!project.id || error) return choose();
    setIsOpen(!isOpen);
    if (!isOpen && window.previewProject) {
      try {
        updateProject(await window.previewProject(project.id));
        setError("");
      } catch {
        setIsOpen(false);
        setError("Can’t read this folder. Choose it again.");
      }
    }
  };
  const count = project.entries?.length;
  const write = project.allowEdits && !listingOnly;
  const PermissionIcon = write ? PencilSquareIcon : LockClosedIcon;
  return (
    <div className="project-controls mx-auto w-full max-w-[768px] text-[13px] text-neutral-700 dark:text-neutral-200">
      <div className="flex items-center flex-wrap gap-1">
        <div className="relative min-w-0 max-w-full" ref={dropdownRef}>
          <button
            type="button"
            className="flex h-8 min-w-0 max-w-full items-center gap-1.5 rounded-lg px-2 font-medium hover:bg-neutral-500/10"
            title={
              project.id
                ? `${project.name} · View or change folder`
                : "Choose a local folder"
            }
            disabled={choosing || (disabled && !project.id)}
            onClick={() => void showPreview()}
            aria-expanded={isOpen}
          >
            <FolderOpenIcon className="size-[17px] shrink-0" />
            <span className="truncate max-w-48">
              {project.name || "Choose a folder"}
            </span>
            {count !== undefined && (
              <span className="shrink-0 text-xs font-normal text-neutral-500 dark:text-neutral-400">
                {count}
                {project.truncated ? "+" : ""} {count === 1 ? "item" : "items"}
              </span>
            )}
            {project.id && <ChevronDownIcon className="size-3 shrink-0" />}
          </button>
          {project.id && (
            <Transition
              {...menuProps}
              aria-label="Folder contents"
              className="composer-menu absolute z-50 flex w-72 flex-col rounded-xl border border-neutral-200 bg-white p-1.5 shadow-lg dark:border-white/10 dark:bg-neutral-800"
            >
              <h3 className="px-2 pt-1.5 pb-2 font-medium truncate">
                {project.name}
              </h3>
              <ul className="min-h-0 overflow-y-auto overscroll-contain select-text">
                {project.entries?.map((entry) => {
                  const Icon = entry.endsWith("/") ? FolderIcon : DocumentIcon;
                  return (
                    <li
                      key={entry}
                      className="flex gap-2 items-center px-2 py-1"
                    >
                      <Icon className="size-4 shrink-0 text-neutral-500 dark:text-neutral-400" />
                      <span className="truncate" title={entry}>
                        {entry}
                      </span>
                    </li>
                  );
                })}
                {count === 0 && (
                  <li className="p-2">No visible files or folders</li>
                )}
              </ul>
              <p className="mt-1 px-2 py-1.5 text-xs text-neutral-500 dark:text-neutral-400">
                {project.truncated ? "Partial listing. " : ""}Hidden and
                excluded items are omitted.
              </p>
              <div className="flex items-center justify-between font-medium">
                <button
                  type="button"
                  className="rounded-lg px-2 py-1.5 hover:bg-neutral-500/10 disabled:opacity-50"
                  onClick={() => void choose()}
                  disabled={choosing || disabled}
                >
                  Change folder…
                </button>
                <button
                  type="button"
                  className="rounded-lg px-2 py-1.5 hover:bg-neutral-500/10 disabled:opacity-50"
                  disabled={choosing || disabled}
                  onClick={() => {
                    setIsOpen(false);
                    disconnect();
                    onReturn();
                  }}
                >
                  Disconnect
                </button>
              </div>
            </Transition>
          )}
        </div>
        <div className="ml-auto flex items-center flex-wrap justify-end gap-1">
          {remote && shared && (
            <button
              type="button"
              className="flex gap-1 items-center px-2 py-1.5 text-xs rounded-lg text-blue-600 dark:text-blue-400 hover:bg-neutral-500/10"
              title="Ask before the next cloud message"
              disabled={disabled}
              onClick={() => updateProject({ sharedModel: undefined })}
            >
              <CloudIcon className="size-4" /> Sharing{" "}
              <XMarkIcon className="size-3" />
            </button>
          )}
          <label className="relative flex h-8 items-center rounded-lg hover:bg-neutral-500/10 has-disabled:opacity-60">
            <PermissionIcon className="pointer-events-none absolute left-2 size-[15px]" />
            <select
              className={`h-full appearance-none cursor-pointer bg-transparent pl-7 pr-6 text-[13px] font-medium disabled:cursor-default ${write ? "w-[177px]" : "w-[117px]"}`}
              aria-label="Project permissions"
              disabled={disabled || choosing || !project.id || listingOnly}
              value={write ? "review" : "read"}
              onChange={(e) =>
                updateProject({ allowEdits: e.target.value === "review" })
              }
            >
              <option value="read">Read only</option>
              <option value="review">Ask before writing</option>
            </select>
            <ChevronDownIcon className="pointer-events-none absolute right-2 size-3" />
          </label>
        </div>
      </div>
      {(error || listingOnly) && (
        <p
          role="status"
          className="px-2 pt-1 text-xs text-neutral-500 dark:text-neutral-400"
        >
          {error ||
            "Folder overview only. Choose a model with tools to open files."}
        </p>
      )}
    </div>
  );
}

export function CloudReview({
  model,
  project,
  skill,
  listingOnly,
  onCancel,
  onShare,
}: {
  model: string;
  project?: ProjectAccess;
  skill?: string;
  listingOnly: boolean;
  onCancel: () => void;
  onShare: (remember: boolean) => void;
}) {
  const [remember, setRemember] = useState(false);
  return (
    <Confirmation
      title={
        <>
          <CloudIcon className="size-5 shrink-0" />
          Share with Ollama Cloud?
        </>
      }
      accept="Share and send"
      onConfirm={() => onShare(remember)}
      onCancel={onCancel}
    >
      <div className="mt-3 space-y-2 text-sm text-neutral-600 dark:text-neutral-300 [overflow-wrap:anywhere]">
        <p>
          <strong>{model}</strong> will receive this conversation, including any
          previous file contents and attachments.
        </p>
        {project && (
          <p>
            It will see the listing of <strong>{project.name}</strong>
            {listingOnly ? "." : " and the contents of files it opens."}{" "}
            {project.allowEdits && !listingOnly
              ? "Each edit still needs your approval."
              : "It can’t write files."}
          </p>
        )}
        {skill && (
          <p>
            Instructions for <strong>/{skill}</strong> will be shared for this
            message.
          </p>
        )}
        <CloudUsage review />
      </div>
      {project && !skill && (
        <label className="mt-4 flex items-start gap-2 text-[13px]">
          <input
            type="checkbox"
            className="mt-0.5 shrink-0"
            checked={remember}
            onChange={(e) => setRemember(e.target.checked)}
          />
          Remember for this model while this folder is connected
        </label>
      )}
    </Confirmation>
  );
}

export function EditRequest({ edit }: { edit: EditReview }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  async function decide(allowed: boolean) {
    setBusy(true);
    try {
      if (!(await window.decideProjectEdit?.(edit.id, allowed)))
        throw new Error();
    } catch {
      setError(true);
      setBusy(false);
    }
  }
  return (
    <section
      className="edit-request mb-3 rounded-xl border border-neutral-200 dark:border-white/15 p-3 text-sm"
      aria-label="Review file change"
    >
      <h3 className="font-semibold break-all">
        {edit.create ? "Create" : "Replace"} <code>{edit.path}</code>?
      </h3>
      <div className="my-3 grid grid-cols-1 gap-2 min-[900px]:grid-cols-2">
        {!edit.create && (
          <div className="min-w-0">
            <p className="text-xs mb-1">Current file</p>
            <pre className="max-h-52 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere] rounded-lg p-2 text-xs select-text bg-red-500/10">
              {edit.before}
            </pre>
          </div>
        )}
        <div className={edit.create ? "col-span-full min-w-0" : "min-w-0"}>
          <p className="text-xs mb-1">Proposed file</p>
          <pre className="max-h-52 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere] rounded-lg p-2 text-xs select-text bg-green-500/10">
            {edit.after || "(Empty file)"}
          </pre>
        </div>
      </div>
      <div className="flex justify-end gap-3">
        {error && <span role="alert">Couldn’t confirm this request.</span>}
        <button
          type="button"
          className="px-3 py-1.5 rounded-lg hover:bg-neutral-500/10"
          disabled={busy}
          onClick={() => void decide(false)}
        >
          Reject
        </button>
        <button
          type="button"
          className="px-3 py-1.5 rounded-lg bg-blue-600 text-white"
          disabled={busy}
          onClick={() => void decide(true)}
        >
          Allow once
        </button>
      </div>
    </section>
  );
}
