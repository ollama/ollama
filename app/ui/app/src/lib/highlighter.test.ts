import { describe, expect, it } from "vitest";
import { loadSyntax } from "./highlighter";

describe("on-demand code highlighting", () => {
  it("falls back to plain text for unsupported or untrusted language names", async () => {
    expect(await loadSyntax("constructor")).toBeNull();
    expect(await loadSyntax("../../other")).toBeNull();
    expect(await loadSyntax("")).toBeNull();
  });
  it("keeps the original source for both appearances and handles concurrent blocks", async () => {
    const source = 'package main\nfunc main() { println("hello") }';
    const [light, dark] = await Promise.all([
      loadSyntax("Go"),
      loadSyntax("go"),
    ]);
    const day = light?.(source, false);
    const night = dark?.(source, true);
    for (const lines of [day, night]) {
      expect(
        lines
          ?.map((row) => row.map((token) => token.content).join(""))
          .join("\n"),
      ).toBe(source);
    }
    expect(day).not.toEqual(night);
  });
});
