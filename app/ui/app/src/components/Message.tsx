import { Message as MessageType, ToolCall, File } from "@/gotypes";
import { attachmentURL } from "@/api";
import Thinking from "./Thinking";
import { MessageDetails } from "./MessageDetails";
import { projectTool, projectPath } from "@/lib/projectTools";
import { FolderIcon, SpeakerWaveIcon } from "@heroicons/react/24/outline";
import StreamingMarkdownContent from "./StreamingMarkdownContent";
import { MediaPreview } from "./MediaPreview";
import { mediaType } from "@/utils/imageUtils";
import CopyButton from "./CopyButton";
import React, { useMemo, useRef } from "react";

const Message = React.memo(
  ({
    message,
    chatId = "",
    onSpeak,
    loadDurationMs,
    onEditMessage,
    messageIndex,
    isStreaming,
    isFaded,
    browserToolResult,
    lastToolQuery,
  }: {
    message: MessageType;
    chatId?: string;
    onSpeak?: (text: string) => void;
    loadDurationMs?: number;
    onEditMessage?: (
      content: string,
      index: number,
      message: MessageType,
    ) => void;
    messageIndex?: number;
    isStreaming: boolean;
    isFaded?: boolean;
    // TODO(drifkin): this type isn't right
    browserToolResult?: BrowserToolResult;
    lastToolQuery?: string;
  }) => {
    if (message.role === "user") {
      return (
        <UserMessage
          chatId={chatId}
          message={message}
          onEditMessage={onEditMessage}
          messageIndex={messageIndex}
          isFaded={isFaded}
        />
      );
    } else {
      return (
        <OtherRoleMessage
          message={message}
          onSpeak={onSpeak}
          loadDurationMs={loadDurationMs}
          isStreaming={isStreaming}
          isFaded={isFaded}
          browserToolResult={browserToolResult}
          lastToolQuery={lastToolQuery}
        />
      );
    }
  },
  (prevProps, nextProps) => {
    return (
      prevProps.chatId === nextProps.chatId &&
      prevProps.message === nextProps.message &&
      prevProps.onSpeak === nextProps.onSpeak &&
      prevProps.loadDurationMs === nextProps.loadDurationMs &&
      prevProps.onEditMessage === nextProps.onEditMessage &&
      prevProps.messageIndex === nextProps.messageIndex &&
      prevProps.isStreaming === nextProps.isStreaming &&
      prevProps.isFaded === nextProps.isFaded &&
      prevProps.lastToolQuery === nextProps.lastToolQuery &&
      prevProps.browserToolResult === nextProps.browserToolResult
    );
  },
);

export default Message;

// TODO(drifkin): fill in more (or generate from go types)
type BrowserToolResult = {
  page_stack: string[];
};

type BrowserToolContent = {
  cursor: number;
  title: string;
  url: string;
  startingLine: number;
  totalLines: number;
  lines: string[];
};

// Example:
/*
[0] Devon Rifkin(search_results_Devon Rifkin)
**viewing lines [0 - 134] of 167**

L0:
L1: 
L2: URL: 
L3: # Search Results
*/

function processBrowserToolContent(content: string): BrowserToolContent {
  const lines = content.split("\n");

  const firstLine = lines[0];
  // For a first line like the following:
  // [0] Page Title(search_results_Query)
  // we want to extract:
  // - cursor: 0
  // - title: Page Title
  // - url: search_results_Query

  // use a regex to extract the cursor, title and URL, all in one shot. It's okay if the page title has parens in it, the very last parens should be the URL
  const firstLineMatch = firstLine.match(/^\[(\d+)\]\s+(.+)\(([^)]+)\)$/);

  const cursor = firstLineMatch ? parseInt(firstLineMatch[1], 10) : 0;
  const title = firstLineMatch ? firstLineMatch[2].trim() : "";
  const url = firstLineMatch ? firstLineMatch[3] : "";

  // Parse the viewing lines info from the second line
  // Example: **viewing lines [0 - 134] of 167**
  const viewingLineMatch = lines[1]?.match(
    /\*\*viewing lines \[(\d+) - (\d+)\] of (\d+)\*\*/,
  );
  const startingLine = viewingLineMatch ? parseInt(viewingLineMatch[1], 10) : 0;
  let totalLines = viewingLineMatch ? parseInt(viewingLineMatch[3], 10) : 0;

  // TEMP(drifkin): waiting for a fix from parth, for now making it so we make
  // sure the total lines is at least as much as the ending line number + 1
  const endingLine = viewingLineMatch ? parseInt(viewingLineMatch[2], 10) : 0;
  totalLines = Math.max(totalLines, endingLine + 1);

  // Extract the actual content lines (skip first 2 lines and empty line 3)
  const contentLines = lines.slice(3).filter((line) => line.startsWith("L"));
  // remove the L<number>: prefix with a regex
  const contentLinesWithoutPrefix = contentLines.map((line) =>
    line.replace(/^L(\d+):\s*/, ""),
  );

  return {
    cursor,
    title,
    url,
    startingLine,
    totalLines,
    lines: contentLinesWithoutPrefix,
  };
}

function BrowserToolResult({
  content,
}: {
  toolResult: BrowserToolResult;
  content: string;
}) {
  const processedContent = useMemo(
    () => processBrowserToolContent(content),
    [content],
  );

  let urlToUse: string | null = null;
  if (processedContent.url.startsWith("http")) {
    urlToUse = processedContent.url;
  }

  const isSearchResults =
    /^search_results_/i.test(processedContent.url) ||
    /_search$/i.test(processedContent.url);

  const term = processedContent.url
    .replace(/^search_results_/i, "")
    .replace(/_search$/i, "");
  const end = processedContent.startingLine + processedContent.lines.length - 1;
  return (
    <MessageDetails
      label={
        <>
          {isSearchResults ? (
            <>
              Search results for <InlineSearchTerm term={term} />
            </>
          ) : (
            <InlineSearchTerm term={processedContent.title} />
          )}
          {urlToUse && <span className="ml-2">({urlToUse})</span>}
          {processedContent.lines.length > 0 && (
            <span className="ml-2">
              (lines {processedContent.startingLine}–{end} of{" "}
              {processedContent.totalLines})
            </span>
          )}
        </>
      }
    >
      <div className="min-w-max font-mono">
        {processedContent.lines.map((line, index) => (
          <div key={index} className="flex whitespace-pre leading-6">
            <span className="mr-3 min-w-10 border-r border-neutral-200 pr-2 text-right tabular-nums dark:border-neutral-700">
              {processedContent.startingLine + index}
            </span>
            {line}
          </div>
        ))}
      </div>
    </MessageDetails>
  );
}

function ToolRoleContent({
  message,
  browserToolResult,
  lastToolQuery,
}: {
  message: MessageType;
  browserToolResult?: BrowserToolResult;
  lastToolQuery?: string;
}) {
  const content = message.content;
  const rawToolResult = message.tool_result as
    | { query?: string; url?: string }
    | undefined;
  const toolName =
    message.tool_name ||
    (message as MessageType & { toolName?: string }).toolName;

  if (toolName && projectTool(toolName))
    return <ProjectResult message={message} toolName={toolName} />;

  if (browserToolResult && typeof browserToolResult === "object") {
    return (
      <BrowserToolResult toolResult={browserToolResult} content={content} />
    );
  }
  return (
    // collapsible tool result with raw json
    <div className="space-y-2">
      {content && !rawToolResult && (
        <pre className="text-xs whitespace-pre-wrap overflow-x-auto bg-neutral-100 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200 p-2 rounded-md max-h-40">
          <code>{content}</code>
        </pre>
      )}

      {rawToolResult && (
        <MessageDetails
          label={
            toolName === "web_search"
              ? "Search results" +
                (lastToolQuery || rawToolResult.query
                  ? " for " + (lastToolQuery || rawToolResult.query)
                  : "")
              : toolName === "web_fetch"
                ? "Fetch results" +
                  (lastToolQuery || rawToolResult.url
                    ? " for " + (lastToolQuery || rawToolResult.url)
                    : "")
                : "Raw tool result"
          }
        >
          <pre className="text-xs text-neutral-800 dark:text-neutral-200">
            <code>
              {typeof rawToolResult === "string"
                ? rawToolResult
                : JSON.stringify(rawToolResult, null, 2)}
            </code>
          </pre>
        </MessageDetails>
      )}
    </div>
  );
}

function InlineSearchTerm({ term }: { term: string }) {
  return (
    // <span className="font-bold before:content-['\201C'] after:content-['\201D']">
    <span className="font-medium">{term}</span>
  );
}

function cursorToPageText(
  cursor: number,
  browserToolResult: BrowserToolResult | undefined,
): string {
  if (browserToolResult) {
    let page = browserToolResult.page_stack[cursor];
    if (page) {
      if (page.startsWith("search_results_")) {
        const searchTerm = page.replace(/^search_results_/, "");
        page = `Search results for "${searchTerm}"`;
      }
      return page;
    }
    return page || "Unknown page";
  }

  if (cursor === undefined) {
    console.warn("cursor is undefined");
    return "Page";
  }

  return `Page #${cursor}`;
}

function cursorToPage(
  cursor: number,
  browserToolResult: BrowserToolResult | undefined,
) {
  const pageText = cursorToPageText(cursor, browserToolResult);

  return (
    <span className="font-medium text-sm text-neutral-500 border border-neutral-200 dark:border-neutral-700 rounded-md px-1 py-0.5">
      {pageText}
    </span>
  );
}

// TODO(drifkin): pull out into another file
function BrowserToolCallDisplay({
  toolCall,
  browserToolResult,
}: {
  toolCall: ToolCall;
  browserToolResult?: BrowserToolResult;
}) {
  const args = JSON.parse(toolCall.function.arguments);
  if (toolCall.function.name === "browser.search") {
    const query = args.query;
    return (
      <div className="text-neutral-600 dark:text-neutral-400 relative mb-3 select-text">
        <svg
          className="fill-current h-4 absolute top-1"
          viewBox="0 0 18 18"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
        </svg>
        <div className="ml-6">
          Searching for <InlineSearchTerm term={query} />
          &#8230;
        </div>
      </div>
    );
  } else if (toolCall.function.name === "browser.open") {
    const cursor = args.cursor;
    const id = args.id;
    const idAllNumeric = !isNaN(Number(id));

    if (idAllNumeric) {
      return (
        <div className="text-neutral-600 dark:text-neutral-400 relative mb-3 select-text">
          <svg
            className="fill-current h-4 absolute top-1"
            viewBox="0 0 18 18"
            xmlns="http://www.w3.org/2000/svg"
          >
            <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
          </svg>
          <div className="ml-6">
            Opening link #{id} from {cursorToPage(cursor, browserToolResult)}
          </div>
        </div>
      );
    } else {
      const loc = args.loc;
      return (
        <div className="text-neutral-600 dark:text-neutral-400 relative mb-3 select-text">
          <svg
            className="fill-current h-4 absolute top-1"
            viewBox="0 0 18 18"
            xmlns="http://www.w3.org/2000/svg"
          >
            <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
          </svg>
          <div className="ml-6">
            {loc
              ? `Scrolling to line ${loc} on ${cursorToPageText(
                  cursor,
                  browserToolResult,
                )}`
              : `Scrolling`}
          </div>
        </div>
      );
    }
  } else if (toolCall.function.name === "browser.find") {
    const cursor = args.cursor;
    const pattern = args.pattern;

    return (
      <div className="text-neutral-600 dark:text-neutral-400 relative mb-3 select-text">
        <svg
          className="fill-current h-4 absolute top-1"
          viewBox="0 0 18 18"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
        </svg>
        <div className="ml-6">
          Searching for <InlineSearchTerm term={pattern} /> on{" "}
          {cursorToPage(cursor, browserToolResult)}
        </div>
      </div>
    );
  }

  return (
    <div>
      <code>name: {toolCall.function.name}</code>
      <pre>
        <code>args: {toolCall.function.arguments}</code>
      </pre>
    </div>
  );
}

export const ProjectResult = React.memo(function ProjectResult({
  message,
  call,
  toolName = message.tool_name,
}: {
  message: MessageType;
  call?: ToolCall;
  toolName?: string;
}) {
  const project = projectTool(toolName);
  if (!project) return null;
  const path = call && projectPath(call);
  if (toolName === "write_file") {
    const declined = message.content === "Edit declined. Do not retry.";
    return (
      <p className="text-[13px] text-neutral-600 dark:text-neutral-300 [overflow-wrap:anywhere]">
        {declined ? (
          path ? (
            <>
              Declined edit to <code>{path}</code>
            </>
          ) : (
            "Edit declined."
          )
        ) : (
          message.content
        )}
      </p>
    );
  }
  const label = path ? (
    <>
      {toolName === "list_files" ? "Listed" : "Read"} <code>{path}</code>
    </>
  ) : (
    project.result
  );
  return (
    <MessageDetails label={label}>
      <pre className="whitespace-pre-wrap [overflow-wrap:anywhere]">
        {message.content}
      </pre>
    </MessageDetails>
  );
});

function ToolCallDisplay({
  toolCall,
  browserToolResult,
}: {
  toolCall: ToolCall;
  browserToolResult?: BrowserToolResult;
}) {
  const project = projectTool(toolCall.function.name);
  if (project) {
    return (
      <div className="text-[13px] text-neutral-500 dark:text-neutral-400">
        {project.label}{" "}
        <code className="[overflow-wrap:anywhere]">
          {projectPath(toolCall)}
        </code>
      </div>
    );
  }
  if (toolCall.function.name === "web_search") {
    let args: Record<string, unknown> | null = null;
    try {
      args = JSON.parse(toolCall.function.arguments) as Record<string, unknown>;
    } catch {
      args = null;
    }
    const query = args && typeof args.query === "string" ? args.query : "";
    return (
      <div className="text-neutral-600 dark:text-neutral-400 relative select-text">
        {/*  Magnifying Glass Icon */}
        <svg
          className="fill-current h-4 absolute top-1"
          viewBox="0 0 18 18"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
        </svg>
        <div className="ml-6">
          Searching for <InlineSearchTerm term={query} />
          &#8230;
        </div>
      </div>
    );
  }

  if (toolCall.function.name === "web_fetch") {
    let args: Record<string, unknown> | null = null;
    try {
      args = JSON.parse(toolCall.function.arguments) as Record<string, unknown>;
    } catch {
      args = null;
    }
    const url = args && typeof args.url === "string" ? args.url : "";
    return (
      <div className="text-neutral-600 dark:text-neutral-400 relative select-text">
        {/* Magnifying Glass Icon */}
        <svg
          className="fill-current h-4 absolute top-1"
          viewBox="0 0 18 18"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path d="M0 7.01367C0 10.8809 3.14648 14.0273 7.01367 14.0273C8.54297 14.0273 9.94043 13.5352 11.0918 12.709L15.416 17.042C15.6182 17.2441 15.8818 17.3408 16.1631 17.3408C16.7607 17.3408 17.1738 16.8926 17.1738 16.3037C17.1738 16.0225 17.0684 15.7676 16.8838 15.583L12.5859 11.2588C13.4912 10.0811 14.0273 8.61328 14.0273 7.01367C14.0273 3.14648 10.8809 0 7.01367 0C3.14648 0 0 3.14648 0 7.01367ZM1.50293 7.01367C1.50293 3.97266 3.97266 1.50293 7.01367 1.50293C10.0547 1.50293 12.5244 3.97266 12.5244 7.01367C12.5244 10.0547 10.0547 12.5244 7.01367 12.5244C3.97266 12.5244 1.50293 10.0547 1.50293 7.01367Z" />
        </svg>
        <div className="ml-6">
          Fetching for <InlineSearchTerm term={url} />
          &#8230;
        </div>
      </div>
    );
  }

  if (!toolCall.function.name.startsWith("browser.")) {
    let preview = "";
    // preview from the tool's JSON arguments.
    try {
      const argsObj = JSON.parse(toolCall.function.arguments) as Record<
        string,
        unknown
      >;
      const preferredKey = [
        "query",
        "url",
        "pattern",
        "id",
        "file",
        "path",
      ].find((k) => Object.prototype.hasOwnProperty.call(argsObj, k));
      if (preferredKey && typeof argsObj[preferredKey] === "string") {
        preview = String(argsObj[preferredKey]);
      }
    } catch (err) {
      console.error(
        "Failed to parse toolCall.function.arguments in Message.tsx:",
        err,
      );
    }

    return (
      <div className="text-neutral-600 dark:text-neutral-400 relative select-text">
        <svg
          className="h-4 w-4 absolute top-1.5"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4" />
        </svg>
        <div className="ml-6">
          Calling <span className="font-mono">{toolCall.function.name}</span>
          {preview ? (
            <>
              : <InlineSearchTerm term={preview} />
            </>
          ) : null}
          &#8230;
        </div>
      </div>
    );
  }

  return (
    <BrowserToolCallDisplay
      toolCall={toolCall}
      browserToolResult={browserToolResult}
    />
  );
}

function UserMessage({
  chatId,
  message,
  onEditMessage,
  messageIndex,
  isFaded,
}: {
  chatId: string;
  message: MessageType;
  onEditMessage?: (
    content: string,
    index: number,
    message: MessageType,
  ) => void;
  messageIndex?: number;
  isFaded?: boolean;
}) {
  const media = message.attachments?.filter((a) => mediaType(a.filename)) ?? [];
  const documents =
    message.attachments?.filter((a) => !mediaType(a.filename)) ?? [];
  const handleEdit = () => {
    if (onEditMessage && messageIndex !== undefined) {
      onEditMessage(message.content, messageIndex, message);
    }
  };

  return (
    <div
      className={`flex flex-col transition-opacity duration-150 ${isFaded ? "opacity-50" : "opacity-100"}`}
    >
      {message.projectName && (
        <div className="mb-1.5 flex max-w-[85%] items-center gap-1.5 self-end text-xs text-neutral-500 dark:text-neutral-400">
          <FolderIcon className="size-3.5 shrink-0" />
          <span className="truncate">{message.projectName}</span>
        </div>
      )}
      {media.length > 0 && (
        <div className="mb-2 flex max-w-[85%] flex-wrap items-end justify-end gap-2 self-end">
          {media.map((attachment, index) => (
            <MediaPreview
              key={index}
              filename={attachment.filename}
              data={attachment.data}
              dataURL={attachmentURL(chatId, attachment.id)}
            />
          ))}
        </div>
      )}

      <div className="message-container mb-6 max-w-[85%] self-end">
        <div
          className="message rounded-[18px] bg-[#edf2fa] px-4 py-2.5 leading-relaxed
                    dark:bg-[#2b3039] dark:text-white group/message relative"
          data-role="user"
        >
          {documents.length > 0 && (
            <div className="flex gap-2 mb-2 overflow-x-auto">
              {documents.map((attachment: File, index: number) => (
                <div
                  key={`file-attachment-${index}`}
                  className="flex items-center gap-2 py-1 px-2 rounded-lg bg-neutral-50 dark:bg-neutral-600/50 transition-colors flex-shrink-0"
                >
                  <svg
                    className="w-3 h-3 text-neutral-400 dark:text-neutral-500 flex-shrink-0"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={1.5}
                      d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                    />
                  </svg>
                  <span className="text-xs text-neutral-600 dark:text-neutral-400 max-w-[120px] truncate">
                    {attachment.filename}
                  </span>
                </div>
              ))}
            </div>
          )}

          <div className="message-content whitespace-pre-wrap [overflow-wrap:anywhere]">
            {message.content}
          </div>

          {/* Edit button */}
          <button
            type="button"
            className={`edit-button absolute -bottom-6 right-1 text-xs
                     ${
                       isFaded
                         ? "opacity-30"
                         : "opacity-0 focus-visible:opacity-100 group-hover/message:opacity-100 text-neutral-500 hover:text-neutral-700 dark:text-neutral-400 dark:hover:text-neutral-200 cursor-pointer"
                     }`}
            onClick={isFaded ? undefined : handleEdit}
          >
            Edit
          </button>
        </div>
      </div>
    </div>
  );
}

function OtherRoleMessage({
  message,
  onSpeak,
  loadDurationMs,
  isStreaming,
  isFaded,
  browserToolResult,
  lastToolQuery,
}: {
  message: MessageType;
  onSpeak?: (text: string) => void;
  loadDurationMs?: number;
  previousMessage?: MessageType;
  isStreaming: boolean;
  isFaded?: boolean;
  // TODO(drifkin): this type isn't right
  browserToolResult?: BrowserToolResult;
  lastToolQuery?: string;
}) {
  const messageRef = useRef<HTMLDivElement>(null);

  return (
    <div
      className={`flex min-w-0 flex-col transition-opacity duration-150 ${message.role === "tool" || (!message.content && message.tool_calls?.length) ? "mb-2" : "mb-6"} ${isFaded ? "opacity-50" : "opacity-100"}`}
    >
      {message.role === "assistant" &&
        message.model &&
        (message.content || message.thinking) && (
          <div className="mb-2 flex items-center gap-2 text-[13px] font-medium text-neutral-500 dark:text-neutral-400">
            <span className="truncate">{message.model}</span>
            {!!loadDurationMs && (
              <span
                className="shrink-0 text-xs font-normal tabular-nums"
                title="Model load time reported by Ollama"
              >
                · Loaded in{" "}
                {loadDurationMs < 1000
                  ? Math.max(1, Math.round(loadDurationMs)) + " ms"
                  : (loadDurationMs / 1000).toFixed(1) + " s"}
              </span>
            )}
          </div>
        )}
      <div className="flex-1 flex flex-col justify-start relative group max-w-none text-wrap break-words">
        {/* Thinking area */}
        {message.thinking && (
          <Thinking
            thinking={message.thinking}
            streaming={isStreaming && !message.content}
            startTime={message.thinkingTimeStart}
            endTime={message.thinkingTimeEnd}
          />
        )}

        {/* Only render content div if there's actual content to show */}
        {(() => {
          // Skip rendering content div for tool messages with structured tool_calls
          if (
            message.role === "tool" &&
            message.tool_calls &&
            message.tool_calls.length > 0
          ) {
            return null;
          }

          if (
            message.role !== "tool" &&
            (!message.content || !message.content.trim())
          ) {
            return null;
          }

          // Render appropriate content
          return (
            <div
              className="max-w-full assistant-message-content [overflow-wrap:anywhere]"
              ref={messageRef}
            >
              {message.role === "tool" ? (
                <ToolRoleContent
                  message={message}
                  browserToolResult={browserToolResult}
                  lastToolQuery={lastToolQuery}
                />
              ) : (
                <StreamingMarkdownContent
                  content={message.content}
                  isStreaming={isStreaming}
                  browserToolResult={browserToolResult as BrowserToolResult}
                />
              )}
            </div>
          );
        })()}
      </div>

      {message.tool_calls && message.tool_calls.length > 0 && (
        <div>
          {message.tool_calls.map((toolCall: ToolCall, index: number) => (
            <ToolCallDisplay
              key={index}
              toolCall={toolCall}
              browserToolResult={browserToolResult}
            />
          ))}
        </div>
      )}

      {message.tool_call && (
        <ToolCallDisplay
          toolCall={message.tool_call}
          browserToolResult={browserToolResult}
        />
      )}

      {!isStreaming &&
        message.role === "assistant" &&
        message.content &&
        message.content.trim() &&
        (!message.tool_calls || message.tool_calls.length === 0) &&
        !message.tool_call && (
          <div className="-ml-1 mt-2 flex items-center gap-1">
            <CopyButton
              content={message.content || ""}
              copyRef={messageRef as React.RefObject<HTMLElement>}
              removeClasses={["copy-button"]}
              size="md"
              showLabels={false}
              className="copy-button z-10 text-neutral-500 dark:text-neutral-400"
              title="Copy"
            />
            {onSpeak && (
              <button
                type="button"
                className="icon-button text-neutral-500 dark:text-neutral-400"
                aria-label="Text to speech"
                title="Text to speech"
                onClick={() =>
                  onSpeak(
                    messageRef.current?.innerText.trim() || message.content,
                  )
                }
              >
                <SpeakerWaveIcon className="size-[18px]" />
              </button>
            )}
          </div>
        )}
    </div>
  );
}
