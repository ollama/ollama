import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";

type State = { state: string; error?: string; identity?: { pid: number; start_ticks: string } };
type Services = { ollama: State };
async function serviceRequest(path: string, data?: object) {
  const response = await fetch("/api/harmony/services" + path, {
    method: data ? "POST" : "GET", headers: { "Content-Type": "application/json" },
    body: data ? JSON.stringify(data) : undefined,
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
export function HarmonyServices() {
  const [services, setServices] = useState<Services | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let disposed = false;
    async function refresh() {
      try {
        const result: Services = await serviceRequest("");
        if (disposed) return;
        setServices(result);
      } catch (e) { if (!disposed) setError(String(e)); }
    }
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => { disposed = true; window.clearInterval(timer); };
  }, []);
  async function action(verb: "start" | "stop" | "restart") {
    if (busy) return;
    setBusy("ollama:" + verb); setError("");
    try {
      await serviceRequest("", { service: "ollama", action: verb });
      setServices(await serviceRequest(""));
    } catch (e) { setError(String(e)); }
    finally { setBusy(""); }
  }
  return <details aria-label="Inference service" className="rounded-xl bg-white dark:bg-neutral-800 p-4 space-y-4">
    <summary className="cursor-pointer font-medium dark:text-white">Inference service</summary>
    <p className="text-sm text-neutral-500">Ollama manages local model loading and hardware acceleration over loopback TCP.</p>
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-4 dark:text-white">
        <span>Ollama service</span>
        <span role="status" aria-label="ollama service status">{services?.ollama.state || "checking"}</span>
      </div>
      {services?.ollama.error && <p className="text-sm text-red-600">{services.ollama.error}</p>}
      <div className="flex flex-wrap gap-2">
        {(["start", "stop", "restart"] as const).map(verb => <Button key={verb} color="white"
          aria-label={verb + " ollama service"}
          disabled={!!busy || !services}
          onClick={() => void action(verb)}>{verb[0].toUpperCase() + verb.slice(1)}</Button>)}
      </div>
    </div>
    {busy && <p role="status" className="text-sm text-neutral-500">{busy}…</p>}
    {error && <p role="alert" className="text-red-600">{error}</p>}
  </details>;
}
