import { useSyncExternalStore } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { installedKey } from "@/lib/modelLibrary";
import { transfersFor } from "@/lib/modelTransfers";

export function useTransfers() {
  const queue = transfersFor(useQueryClient());
  const entries = useSyncExternalStore(queue.subscribe, queue.snapshot);
  const find = (name: string) =>
    entries.find((entry) => installedKey(entry.name) === installedKey(name));
  return { queue, entries, find };
}
