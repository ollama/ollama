import React from "react";
import {
  Streamdown,
  defaultRehypePlugins,
  defaultRemarkPlugins,
} from "streamdown";
import remarkCitationParser from "@/utils/remarkCitationParser";
import CopyButton from "./CopyButton";
import type { loadSyntax } from "@/lib/highlighter";

interface StreamingMarkdownContentProps {
  content: string;
  isStreaming?: boolean;
  size?: "sm" | "md" | "lg";
  browserToolResult?: { page_stack?: string[] };
}

// Helper to extract text from React nodes
const extractText = (node: React.ReactNode): string => {
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (!node) return "";
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  if (Array.isArray(node)) {
    return node.map(extractText).join("");
  }
  return "";
};

const safeRehypePlugins = [defaultRehypePlugins.katex];

type Syntax = Awaited<ReturnType<typeof loadSyntax>>;
const StreamingCode = React.createContext(false);
const darkTheme =
  typeof window !== "undefined"
    ? window.matchMedia?.("(prefers-color-scheme: dark)")
    : undefined;
const darkMode = () => darkTheme?.matches ?? false;
function onThemeChange(refresh: () => void) {
  darkTheme?.addEventListener("change", refresh);
  return () => darkTheme?.removeEventListener("change", refresh);
}

const CodeBlock = React.memo(
  ({ children }: React.HTMLAttributes<HTMLPreElement>) => {
    const language = React.isValidElement<{ className?: string }>(children)
      ? (children.props.className?.match(/(?:^|\s)language-(\S+)/)?.[1] ?? "")
      : "";
    const text = extractText(children);
    const block = React.useRef<HTMLDivElement>(null);
    const streaming = React.useContext(StreamingCode);
    const dark = React.useSyncExternalStore(
      onThemeChange,
      darkMode,
      () => false,
    );
    const [syntax, setSyntax] = React.useState<{
      language: string;
      tokenize: Syntax;
    }>();
    // Keep large pastes and incomplete code as plain, selectable text.
    const ready = !!language && !streaming && text.length <= 48 * 1024;
    React.useEffect(() => {
      if (!ready || !block.current) return;
      let active = true;
      const load = () => {
        void import("@/lib/highlighter")
          .then(({ loadSyntax }) => loadSyntax(language))
          .then((tokenize) => {
            if (active && tokenize) setSyntax({ language, tokenize });
          })
          .catch(() => {
            /* Keep the original text if a grammar cannot load. */
          });
      };
      if (typeof IntersectionObserver === "undefined") {
        load();
        return () => {
          active = false;
        };
      }
      const observer = new IntersectionObserver(
        ([entry]) => {
          if (entry.isIntersecting) {
            observer.disconnect();
            load();
          }
        },
        { rootMargin: "300px" },
      );
      observer.observe(block.current);
      return () => {
        active = false;
        observer.disconnect();
      };
    }, [language, ready]);
    const tokens = React.useMemo(() => {
      if (!ready || syntax?.language !== language) return;
      try {
        return syntax.tokenize?.(text, dark);
      } catch {
        return;
      }
    }, [text, dark, syntax, language, ready]);

    return (
      <div
        ref={block}
        className="relative my-3 max-w-full rounded-xl bg-neutral-100 dark:bg-neutral-800 overflow-hidden"
      >
        <div className="flex items-center select-none">
          {language && (
            <div className="min-w-0 truncate text-[13px] text-neutral-500 dark:text-neutral-400 font-mono px-4 py-2">
              {language}
            </div>
          )}
          <CopyButton
            content={text}
            showLabels
            className="copy-button shrink-0 text-neutral-500 dark:text-neutral-400 ml-auto"
          />
        </div>
        <pre className="m-0 text-sm overflow-x-auto px-4 pb-4">
          <code className="font-mono text-sm">
            {tokens
              ? tokens.map((line, i) => (
                  <React.Fragment key={i}>
                    {line.map((token, j) => (
                      <span key={j} style={{ color: token.color }}>
                        {token.content}
                      </span>
                    ))}
                    {i < tokens.length - 1 && "\n"}
                  </React.Fragment>
                ))
              : text}
          </code>
        </pre>
      </div>
    );
  },
);

const StreamingMarkdownContent: React.FC<StreamingMarkdownContentProps> =
  React.memo(({ content, isStreaming = false, size, browserToolResult }) => {
    // Build the remark plugins array - keep default GFM and Math, add citations
    const remarkPlugins = React.useMemo(() => {
      return [
        defaultRemarkPlugins.gfm,
        defaultRemarkPlugins.math,
        remarkCitationParser,
      ];
    }, []);

    return (
      <div
        className={`
          max-w-full
          ${size === "sm" ? "prose-sm" : size === "lg" ? "prose-lg" : ""}
          prose
          prose-neutral
          prose-headings:font-semibold
          prose:text-neutral-800
          prose-strong:font-semibold
          prose-ul:marker:text-neutral-700
          prose-li:marker:text-neutral-700
          prose-headings:text-neutral-800
          prose-pre:bg-transparent
          prose-pre:rounded-xl
          prose-pre:text-neutral-800
          prose-pre:font-normal
          prose-pre:my-0
          prose-pre:max-w-full
          prose-pre:pt-1
          [&_table]:border-collapse
          [&_table]:w-full
          [&_table]:border
          [&_table]:border-neutral-200
          [&_table]:rounded-lg
          [&_table]:overflow-hidden
          [&_th]:px-3
          [&_th]:py-2
          [&_th]:text-left
          [&_th]:font-semibold
          [&_th]:border-b
          [&_th]:border-r
          [&_th]:border-neutral-200
          [&_th:last-child]:border-r-0
          [&_td]:px-3
          [&_td]:py-2
          [&_td]:border-r
          [&_td]:border-neutral-200
          [&_td:last-child]:border-r-0
          [&_tbody_tr:not(:last-child)_td]:border-b
          [&_code:not(pre_code)]:text-neutral-700
          [&_code:not(pre_code)]:bg-neutral-100
          [&_code:not(pre_code)]:font-normal
          [&_code:not(pre_code)]:px-1.5
          [&_code:not(pre_code)]:py-0.5
          [&_code:not(pre_code)]:rounded-md
          [&_code:not(pre_code)]:text-[90%]
          [&_code:not(pre_code)]:before:hidden
          [&_code:not(pre_code)]:after:hidden
          dark:prose-invert
          dark:prose:text-neutral-200
          dark:prose-pre:bg-none
          dark:prose-headings:text-neutral-200
          dark:prose-strong:text-neutral-200
          dark:prose-pre:text-neutral-200
          dark:prose:pre:text-neutral-200
          dark:[&_table]:border-neutral-700
          dark:[&_thead]:bg-neutral-800
          dark:[&_th]:border-neutral-700
          dark:[&_td]:border-neutral-700
          dark:[&_code:not(pre_code)]:text-neutral-200
          dark:[&_code:not(pre_code)]:bg-neutral-800
          dark:[&_code:not(pre_code)]:font-normal
          dark:prose-ul:marker:text-neutral-300
          dark:prose-li:marker:text-neutral-300
          break-words
        `}
      >
        <StreamingMarkdownErrorBoundary
          content={content}
          isStreaming={isStreaming}
        >
          <StreamingCode.Provider value={isStreaming}>
            <Streamdown
              parseIncompleteMarkdown={isStreaming}
              isAnimating={isStreaming}
              rehypePlugins={safeRehypePlugins}
              remarkPlugins={remarkPlugins}
              controls={false}
              components={{
                img: ({ alt }: React.ImgHTMLAttributes<HTMLImageElement>) =>
                  alt ? <span>{alt}</span> : null,
                pre: CodeBlock,
                table: ({
                  children,
                  ...props
                }: React.HTMLAttributes<HTMLTableElement>) => (
                  <div className="overflow-x-auto max-w-full">
                    <table
                      {...props}
                      className="border-collapse w-full border border-neutral-200 dark:border-neutral-700 rounded-lg overflow-hidden"
                    >
                      {children}
                    </table>
                  </div>
                ),
                // @ts-expect-error: custom citation type
                "ol-citation": ({
                  cursor,
                }: {
                  cursor: number;
                  start: number;
                  end: number;
                }) => {
                  const pageStack = browserToolResult?.page_stack;
                  const hasValidPage = pageStack && cursor < pageStack.length;
                  const pageUrl = hasValidPage ? pageStack[cursor] : null;

                  const getPageTitle = (url: string) => {
                    if (url.startsWith("search_results_")) {
                      const searchTerm = url.substring(
                        "search_results_".length,
                      );
                      return `Search: ${searchTerm}`;
                    }
                    try {
                      const urlObj = new URL(url);
                      return urlObj.hostname;
                    } catch {
                      return url;
                    }
                  };

                  const citationElement = (
                    <span className="text-xs text-neutral-500 dark:text-neutral-400 bg-neutral-100 dark:bg-neutral-800 rounded-full px-2 py-1 ml-1">
                      [{cursor}]
                    </span>
                  );

                  if (pageUrl && pageUrl.startsWith("http")) {
                    return (
                      <a
                        href={pageUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center hover:opacity-80 transition-opacity no-underline"
                        title={getPageTitle(pageUrl)}
                      >
                        {citationElement}
                      </a>
                    );
                  }

                  return citationElement;
                },
              }}
            >
              {content}
            </Streamdown>
          </StreamingCode.Provider>
        </StreamingMarkdownErrorBoundary>
      </div>
    );
  });

interface StreamingMarkdownErrorBoundaryProps {
  content: string;
  children: React.ReactNode;
  isStreaming: boolean;
}

// Sometimes remark will throw errors, particularly when rendering math. We add
// this fallback to show the plain text content if there's an error, and then we
// retry rendering the content if the content changes OR if we change our
// streaming state (because we render things differently when in streaming mode
// v. not, so for some cases we'll automatically recover once streaming is over)
//
// This should not be relied on for anything known to be broken (any known
// errors should be fixed!), but it's necessary to not break the full UI because
// of some bad markdown
class StreamingMarkdownErrorBoundary extends React.Component<
  StreamingMarkdownErrorBoundaryProps,
  { hasError: boolean }
> {
  constructor(props: StreamingMarkdownErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  componentDidUpdate(prevProps: StreamingMarkdownErrorBoundaryProps) {
    if (
      prevProps.isStreaming !== this.props.isStreaming ||
      prevProps.content !== this.props.content
    ) {
      this.setState({ hasError: false });
    }
  }

  static getDerivedStateFromError(/*_error: Error*/) {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: { componentStack: string }) {
    console.error(
      "StreamingMarkdownContent: caught rendering error",
      error,
      info,
    );
  }

  render() {
    if (this.state.hasError) {
      // TODO(drifkin): render this more nicely so it's not so jarring. For
      // example, probably want to render newlines, etc. But let's not get too
      // fancy because then we'll end up needing an ErrorBoundaryErrorBoundary
      // :upside_down_face:
      return <div>{this.props.content}</div>;
    }

    return this.props.children;
  }
}

export default StreamingMarkdownContent;
