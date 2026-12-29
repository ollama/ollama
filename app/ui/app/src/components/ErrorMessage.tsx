import { ExclamationCircleIcon, XMarkIcon } from "@heroicons/react/24/outline";
import type { ErrorEvent } from "@/gotypes";

interface ErrorMessageProps {
  error: ErrorEvent;
  onDismiss?: () => void;
}

const renderWithLinks = (text: string) => {
  const urlRegex =
    /(https?:\/\/(?!127\.|localhost|0\.0\.0\.0|10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)[^\s]+)/g;

  const urls: string[] = [];
  let match;
  while ((match = urlRegex.exec(text)) !== null) {
    urls.push(match[0]);
  }

  urlRegex.lastIndex = 0;

  // Split text by URLs
  // for example if the text is "connection failed. Try visiting https://ollama.com or check https://ollama.com/doc for help"
  // then the parsed parts will be ["connection failed. Try visiting ", "https://ollama.com", " or check ", "https://ollama.com/doc", " for help"]
  const parts = text.split(urlRegex);

  return parts.map((part, index) => {
    if (urls.includes(part)) {
      return (
        <a
          key={index}
          href={part}
          target="_blank"
          rel="noopener noreferrer"
          className="underline break-all"
          onClick={(e) => {
            e.stopPropagation();
          }}
        >
          {part}
        </a>
      );
    }
    return part;
  });
};

export const ErrorMessage = ({ error, onDismiss }: ErrorMessageProps) => {
  return (
    <div
      role="alert"
      className="mb-3 flex w-full items-start gap-2 rounded-xl bg-red-500/[0.07] px-3 py-2.5 text-sm text-red-800 dark:text-red-200"
    >
      <ExclamationCircleIcon className="mt-0.5 size-4 shrink-0" />
      <span className="min-w-0 [overflow-wrap:anywhere]">
        {renderWithLinks(error.error)}
      </span>
      {onDismiss && (
        <button
          type="button"
          className="ml-auto shrink-0 rounded-md p-0.5 hover:bg-neutral-500/10"
          onClick={onDismiss}
          aria-label="Dismiss error"
        >
          <XMarkIcon className="size-4" />
        </button>
      )}
    </div>
  );
};
