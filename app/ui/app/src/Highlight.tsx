import dockerfile from "highlight.js/lib/languages/dockerfile";
import powershell from "highlight.js/lib/languages/powershell";
import { common, createLowlight } from "lowlight";
import { memo, type ReactNode } from "react";

const lowlight = createLowlight({ ...common, dockerfile, powershell });
type Node = ReturnType<typeof lowlight.highlight>["children"][number];

// Highlight is code in its language's colors (.hljs-* in index.css), or as it
// is when the reply names no language it knows. It's drawn again only as the
// code changes, so one that's done costs nothing as the rest streams in.
export const Highlight = memo(function Highlight({
  code,
  language,
}: {
  code: string;
  language: string;
}) {
  if (!lowlight.registered(language)) return code;
  return draw(lowlight.highlight(language, code).children);
});

function draw(nodes: Node[]): ReactNode {
  return nodes.map((n, i) =>
    n.type === "element" ? (
      <span key={i} className={(n.properties.className as string[])?.join(" ")}>
        {draw(n.children)}
      </span>
    ) : n.type === "text" ? (
      n.value
    ) : null,
  );
}
