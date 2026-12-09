import assert from "node:assert/strict";
import {test} from "node:test";
import {readResultText, shortenToolText} from "./tool-output.ts";

test("a shortened read reports only the visible range", () => {
  const page = shortenToolText("maple\n雪\nnot fully visible\nlast line", 13, 18);
  assert.equal(page, "maple\n雪\n[Showing lines 18–19. More content omitted.]");
  assert.equal(shortenToolText("雪".repeat(10), 5, 7), "雪\n[Line 7 truncated.]");
  assert.equal(shortenToolText("unseen line", 0, 7), "[File content omitted.]");
});

test("Pi's read footer reports omitted lines without changing file content", () => {
  const text = "one\ntwo\n\n[8 more lines in file. Use offset=7 to continue.]";
  assert.equal(readResultText(text, 100, 5, 2), "one\ntwo\n\n[8 more lines in file.]");
  assert.equal(readResultText(text, 4, 5, 2), "one\n[Showing line 5. More content omitted.]");
  assert.equal(readResultText(text, 100, 5, 4), text);
  assert.equal(readResultText("native continuation footer", 100, 5, undefined,
    {content: "one\ntwo", outputLines: 2, firstLineExceedsLimit: false}),
    "one\ntwo\n\n[Showing lines 5–6. More content omitted.]");
});

test("a shortened command keeps its ending and the full-output path", () => {
  const result = shortenToolText("start\n" + "雪".repeat(200) + "\nfailed", 30, undefined, "/tmp/build.log");
  assert.match(result, /^start/);
  assert.match(result, /Full output: \/tmp\/build\.log/);
  assert.match(result, /failed$/);
  assert.ok(!result.includes("\uFFFD"));
});
