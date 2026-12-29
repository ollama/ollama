import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowPathIcon } from "@heroicons/react/20/solid";
import { Button } from "@/components/ui/button";
import Logo from "@/components/Logo";
import { checkForUpdate, getAppVersion } from "@/api";
import { describeUpdateCheck, type UpdateCheckState } from "@/lib/updateStatus";

interface AboutSettingsProps {
  autoUpdateEnabled: boolean;
}

export default function AboutSettings({
  autoUpdateEnabled,
}: AboutSettingsProps) {
  const { data: version } = useQuery({
    queryKey: ["appVersion"],
    queryFn: getAppVersion,
    staleTime: Infinity,
  });
  const [check, setCheck] = useState<UpdateCheckState>({ status: "idle" });

  const handleCheck = async () => {
    setCheck({ status: "checking" });
    try {
      setCheck({ status: "done", result: await checkForUpdate() });
    } catch (error) {
      setCheck({
        status: "error",
        message:
          error instanceof Error
            ? error.message
            : "Failed to check for updates",
      });
    }
  };

  const message = describeUpdateCheck(check, autoUpdateEnabled);
  const currentVersion =
    (check.status === "done" && check.result.currentVersion) || version;

  return (
    <section aria-labelledby="about-settings-heading" className="space-y-2">
      <h2
        id="about-settings-heading"
        className="px-1 text-xs font-medium uppercase tracking-wider text-neutral-400 dark:text-neutral-500"
      >
        About
      </h2>
      <div className="overflow-hidden rounded-xl bg-white p-4 dark:bg-neutral-800">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Logo size={36} containerClassName="" showBackground={false} />
            <div>
              <p className="text-sm font-semibold text-neutral-900 dark:text-white">
                Ollama
              </p>
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                {currentVersion
                  ? `Version ${currentVersion}`
                  : "Version unknown"}
              </p>
            </div>
          </div>
          <Button
            type="button"
            color="white"
            className="px-3"
            disabled={check.status === "checking"}
            onClick={() => void handleCheck()}
          >
            {check.status === "checking" && (
              <ArrowPathIcon data-slot="icon" className="animate-spin" />
            )}
            {check.status === "checking" ? "Checking…" : "Check for updates"}
          </Button>
        </div>
        {message && (
          <p
            role={check.status === "error" ? "alert" : "status"}
            className={
              check.status === "error"
                ? "mt-3 text-xs text-red-600 dark:text-red-400"
                : "mt-3 text-xs text-neutral-600 dark:text-neutral-300"
            }
          >
            {message}
          </p>
        )}
      </div>
    </section>
  );
}
