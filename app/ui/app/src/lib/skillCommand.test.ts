import { describe, expect, it } from "vitest";
import { skillCommand, selectSkill, matchingSkills } from "./skillCommand";

describe("skill commands", () => {
  it("only offers completions for an unfinished slash command", () => {
    expect(skillCommand("/").prefix).toBe("");
    expect(skillCommand("/rev").prefix).toBe("rev");
    for (const text of [
      "/review ",
      "/review change",
      "/etc/config",
      "path/to/item",
      "/Users/example",
      "//comment",
    ]) {
      expect(skillCommand(text).prefix).toBeUndefined();
    }
    expect(skillCommand("/code-review\nExplain").name).toBe("code-review");
  });
  it("ranks names first and excludes unrelated descriptions in slash completions", () => {
    const skills = [
      { name: "design", description: "Try the impeccable skill" },
      { name: "impeccable-ui", description: "Review" },
      { name: "impeccable", description: "Audit" },
    ];
    expect(matchingSkills(skills, "/impe", true)).toEqual(skills.slice(1));
    expect(matchingSkills(skills, "Impeccable", false)).toEqual([
      skills[2],
      skills[1],
      skills[0],
    ]);
    expect(matchingSkills(skills, "", true)).toEqual(skills);
  });

  it("replaces partial or active commands and keeps paths and prompts", () => {
    expect(selectSkill("/rev", "review")).toBe("/review ");
    expect(selectSkill("/review Explain this", "check", "review")).toBe(
      "/check Explain this",
    );
    expect(selectSkill("/tmp/project", "review")).toBe("/review /tmp/project");
    expect(selectSkill("What changed?", "review")).toBe(
      "/review What changed?",
    );
  });
});
