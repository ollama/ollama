import { expect, it } from "vitest";
import { Message, ToolCall } from "@/gotypes";
import { projectSteps, projectPath } from "./projectTools";

function step(name: string, path: string) {
  return new ToolCall({
    function: { name, arguments: JSON.stringify({ path }) },
  });
}
const requests = new Message({
  role: "assistant",
  tool_calls: [step("list_files", "."), step("read_file", "README.md")],
});
const list = new Message({ role: "tool", tool_name: "list_files" });
const read = new Message({ role: "tool", tool_name: "read_file" });
it("pairs project results with their relative paths without changing indices", () => {
  const { calls, merged } = projectSteps([requests, list, read]);
  expect(Array.from(merged)).toEqual([0]);
  expect(projectPath(calls.get(1)!)).toBe(".");
  expect(projectPath(calls.get(2)!)).toBe("README.md");
});
it("keeps streaming, mismatched and mixed text responses visible", () => {
  for (const rows of [
    [requests, list],
    [requests, read, list],
    [new Message({ ...requests, content: "Reading now" }), list, read],
  ]) {
    expect(projectSteps(rows).merged.size).toBe(0);
  }
  expect(projectPath(step("list_files", ""))).toBe(".");
});
