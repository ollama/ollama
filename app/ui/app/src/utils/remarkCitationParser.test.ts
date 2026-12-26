import { remark } from "remark";
import { expect, it } from "vitest";
import remarkCitationParser from "./remarkCitationParser";

it("parses a single-line citation before a line range", () => {
  const parser = remark().use(remarkCitationParser);
  const tree = parser.runSync(parser.parse("See 【1†L3】 and 【2†L4-L9】."));

  expect(tree).toMatchObject({
    children: [
      {
        type: "paragraph",
        children: [
          { type: "text", value: "See " },
          { type: "custom-citation", data: { hProperties: { cursor: "1" } } },
          { type: "text", value: " and " },
          {
            type: "custom-citation",
            data: { hProperties: { cursor: "2", start: "4", end: "9" } },
          },
          { type: "text", value: "." },
        ],
      },
    ],
  });
});
