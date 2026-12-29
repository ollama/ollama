import { useEffect, useState } from "react";
import {
  ArrowDownTrayIcon,
  ClipboardDocumentIcon,
} from "@heroicons/react/24/outline";
import { copyTextToClipboard } from "@/utils/clipboard";
import {
  asDataURL,
  cosineSimilarity,
  decisionScores,
  type StudioResult,
} from "@/lib/studio";
import { formatBytes } from "@/lib/formatBytes";

function SpeechOutput({ audio }: { audio: Blob }) {
  const [url, setURL] = useState("");
  const [message, setMessage] = useState("");
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    const link = URL.createObjectURL(audio);
    setURL(link);
    return () => URL.revokeObjectURL(link);
  }, [audio]);
  async function save() {
    setSaving(true);
    setMessage("");
    try {
      if (window.webview?.saveSpeech) {
        const data = await asDataURL(audio);
        if (await window.webview.saveSpeech(data.split(",")[1]))
          setMessage("WAV saved.");
      } else {
        const a = document.createElement("a");
        a.download = "Speech.wav";
        a.href = url;
        a.click();
      }
    } catch (reason) {
      setMessage(
        reason instanceof Error
          ? reason.message
          : "Couldn’t save this recording.",
      );
    } finally {
      setSaving(false);
    }
  }
  return (
    <>
      {url && (
        <audio
          aria-label="Generated speech"
          className="w-full mt-2"
          src={url}
          controls
          preload="metadata"
        />
      )}
      <div className="mt-3 flex items-center justify-between gap-2 flex-wrap">
        <span role="status" className="text-xs model-muted">
          {message || "WAV · " + formatBytes(audio.size)}
        </span>
        <button
          className="model-button"
          disabled={!url || saving}
          onClick={() => void save()}
        >
          <ArrowDownTrayIcon className="size-4" />
          Save WAV
        </button>
      </div>
    </>
  );
}

function Scores({ answer }: { answer: NonNullable<StudioResult["answer"]> }) {
  const rows = decisionScores(answer);
  return (
    <div className="mt-3 space-y-3">
      {rows.map(({ label, value }) => (
        <div key={label}>
          <div className="mb-1.5 flex justify-between gap-2">
            <span className="break-words">{label}</span>
            <span className="tabular-nums model-muted">
              {(value * 100).toFixed(1)}%
            </span>
          </div>
          <progress
            max={1}
            value={value}
            aria-label={label}
            className="context-progress block w-full h-1.5"
          />
        </div>
      ))}
    </div>
  );
}

function Vectors({ vectors }: { vectors: number[][] }) {
  const dimensions = vectors[0]?.length ?? 0;
  const similarity =
    vectors.length === 2 ? cosineSimilarity(vectors[0], vectors[1]) : undefined;
  return (
    <>
      {similarity !== undefined && (
        <div className="mt-2">
          <div className="flex items-center justify-between gap-2">
            <span>Cosine similarity</span>
            <strong className="tabular-nums font-semibold">
              {similarity.toFixed(4)}
            </strong>
          </div>
          <div className="relative my-2 h-1.5 rounded-full bg-neutral-200 dark:bg-neutral-700">
            <span
              className="absolute -top-1 size-3.5 -translate-x-1/2 rounded-full bg-neutral-900 ring-2 ring-white dark:bg-white dark:ring-neutral-800"
              style={{ left: `${(similarity + 1) * 50}%` }}
            />
          </div>
          <div className="flex justify-between model-muted text-xs">
            <span>−1</span>
            <span>0</span>
            <span>+1</span>
          </div>
        </div>
      )}
      {vectors.length === 2 && similarity === undefined && (
        <p className="model-muted mt-2">These vectors cannot be compared.</p>
      )}
      <p className="model-meta">
        {dimensions.toLocaleString()} dimensions ·{" "}
        {vectors.length === 1 ? "1 embedding" : "2 embeddings"}
      </p>
      {vectors.map((row, index) => (
        <div
          key={index}
          className="mt-2 text-xs truncate font-mono model-muted"
        >
          [
          {row
            .slice(0, 6)
            .map((value) => value.toFixed(4))
            .join(", ")}
          {row.length > 6 ? ", …" : ""}]
        </div>
      ))}
    </>
  );
}

export function StudioOutput({ result }: { result: StudioResult }) {
  const [copied, setCopied] = useState("");
  const { text, answer, embeddings, audio } = result;
  const copy = async () => {
    const value = text ?? JSON.stringify(answer ?? embeddings);
    setCopied((await copyTextToClipboard(value)) ? "Copied" : "Copy failed");
  };
  return (
    <section
      aria-label="Result"
      className="model-results rounded-2xl bg-neutral-500/[.07] dark:bg-white/[.055] px-4 py-3"
    >
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">Result</h3>
        {!audio && (
          <button
            className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 text-xs hover:bg-neutral-500/10"
            onClick={() => void copy()}
          >
            <ClipboardDocumentIcon className="size-4" />
            {copied || (text !== undefined ? "Copy" : "Copy JSON")}
          </button>
        )}
      </div>
      {audio && <SpeechOutput audio={audio} />}
      {text !== undefined && (
        <p className="mt-2 whitespace-pre-wrap select-text text-[15px] leading-6 [overflow-wrap:anywhere]">
          {text || "No speech detected."}
        </p>
      )}
      {answer && <Scores answer={answer} />}
      {embeddings && <Vectors vectors={embeddings} />}
      {!!result.load_duration && (
        <p className="model-meta">
          Loaded in {(result.load_duration / 1e9).toFixed(1)} s
        </p>
      )}
    </section>
  );
}
