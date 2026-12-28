import type { Message, ToolCall } from "@/gotypes";

const projectTools = {
  read_file: { label: "Read file", result: "File contents" },
  write_file: { label: "Proposed edit", result: "Edit result" },
  list_files: { label: "List files", result: "Folder contents" },
};

export function projectTool(name: string | undefined) {
  return name && Object.prototype.hasOwnProperty.call(projectTools, name)
    ? projectTools[name as keyof typeof projectTools]
    : undefined;
}

export function projectPath(call: ToolCall) {
  try {
    const { path } = JSON.parse(call.function.arguments);
    if (typeof path === "string" && path) return path;
  } catch {
    // Older conversations may not have saved arguments.
  }
  return call.function.name === "list_files" ? "." : "";
}

// Desktop tools run in call order. Only collapse a complete, matching set,
// keeping the original message indices for history, search and editing.
export function projectSteps(messages: Message[]) {
  const calls = new Map<number, ToolCall>();
  const merged = new Set<number>();
  for (const [index, message] of messages.entries()) {
    if (message.role !== "assistant" || message.content || message.thinking)
      continue;
    const steps = message.tool_calls;
    if (
      !steps?.length ||
      !steps.every((call, offset) => {
        const result = messages[index + offset + 1];
        return (
          projectTool(call.function.name) &&
          result?.role === "tool" &&
          result.tool_name === call.function.name
        );
      })
    )
      continue;
    merged.add(index);
    steps.forEach((call, offset) => calls.set(index + offset + 1, call));
  }
  return { calls, merged };
}
