import {
  ArrowUpRightIcon,
  ChevronDownIcon,
  MagnifyingGlassIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import { useRef } from "react";
import { libraryURL } from "@/lib/modelLibrary";

export function ModelSearch({
  value,
  placeholder,
  onChange,
  focus = false,
}: {
  value: string;
  placeholder: string;
  onChange: (next: string) => void;
  focus?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="model-search">
      <MagnifyingGlassIcon className="model-muted size-[18px] shrink-0" />
      <input
        ref={input}
        data-autofocus={focus || undefined}
        aria-label={placeholder}
        placeholder={placeholder}
        value={value}
        className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-neutral-500 dark:placeholder:text-neutral-400"
        spellCheck={false}
        autoComplete="off"
        autoCorrect="off"
        autoCapitalize="off"
        maxLength={120}
        onChange={(event) => onChange(event.target.value)}
      />
      {value && (
        <button
          aria-label="Clear search"
          onClick={() => {
            onChange("");
            input.current?.focus();
          }}
          className="model-muted rounded-md hover:text-current"
        >
          <XMarkIcon className="size-4" />
        </button>
      )}
    </div>
  );
}

export function ModelSelect({
  label,
  disabled,
  options,
  value,
  onChange,
}: {
  label: string;
  disabled?: boolean;
  options: Record<string, string>;
  value: string;
  onChange: (next: string) => void;
}) {
  return (
    <label className="model-select">
      <select
        disabled={disabled}
        value={value}
        aria-label={label}
        data-chosen={!!value}
        onChange={(event) => onChange(event.target.value)}
      >
        {Object.entries(options)
          .sort(([a], [b]) => (a === "" ? -1 : b === "" ? 1 : 0))
          .map(([v, text]) => (
            <option key={v} value={v}>
              {text}
            </option>
          ))}
      </select>
      <ChevronDownIcon className="pointer-events-none absolute right-2 size-3 stroke-2" />
    </label>
  );
}

export function OpenLibraryPage({ name }: { name?: string }) {
  const label = name ? "View model on ollama.com" : "Browse on ollama.com";
  return (
    <button
      aria-label={label}
      title={label}
      className="icon-button model-muted"
      onClick={() => window.open(libraryURL(name), "_blank")}
    >
      <ArrowUpRightIcon className="size-4 stroke-2" />
    </button>
  );
}

export function ModelNotice({
  message,
  retry,
  label = "Try again",
}: {
  message: string;
  retry?: () => void;
  label?: string;
}) {
  return (
    <div role="status" className="py-9 px-4 text-center text-sm model-muted">
      <p>{message}</p>
      {retry && (
        <button
          className="model-button mt-3 text-neutral-800 dark:text-white"
          onClick={retry}
        >
          {label}
        </button>
      )}
    </div>
  );
}
