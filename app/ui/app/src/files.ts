import { hotkey } from "./hotkey";

// Keep the limit in app/ui/files.go. Check before reading the file contents
// and again when adding them, since another batch may have finished first.
export function checkFileCount(count: number) {
  if (count > 10) throw new Error("You can add up to 10 files per message");
}

export function pasteShortcut(e: KeyboardEvent) {
  return (e.ctrlKey || e.metaKey) && !e.altKey && hotkey(e) === "v";
}

// A copied selection can include an image of the same text. Let the
// browser paste the text in that case.
export function pastedFiles(data: DataTransfer) {
  return data.getData("text/plain").trim() ? [] : [...data.files];
}

// Read the top level of dropped folders, as the previous app did. Capture
// all the items before awaiting anything: a drop only grants access during
// the event handler.
export async function droppedFiles(data: DataTransfer): Promise<File[]> {
  if (!data.items?.length) return [...data.files];
  const items = [...data.items]
    .filter((item) => item.kind === "file")
    .map((item) => {
      const entry = item.webkitGetAsEntry?.();
      return entry?.isDirectory
        ? (entry as FileSystemDirectoryEntry)
        : item.getAsFile();
    });
  if (!items.length) return [...data.files];
  const files: File[] = [];
  for (const item of items) {
    if (!item) continue;
    if (!("isDirectory" in item)) {
      files.push(item);
      continue;
    }
    const reader = item.createReader();
    for (;;) {
      const batch = await new Promise<FileSystemEntry[]>((resolve, reject) =>
        reader.readEntries(resolve, reject),
      );
      if (!batch.length) break;
      for (const entry of batch) {
        if (!entry.isFile) continue;
        checkFileCount(files.length + 1);
        const file = await new Promise<File>((resolve, reject) =>
          (entry as FileSystemFileEntry).file(resolve, reject),
        );
        files.push(file);
      }
    }
  }
  if (!files.length) throw new Error("No files found in the dropped folder");
  return files;
}
