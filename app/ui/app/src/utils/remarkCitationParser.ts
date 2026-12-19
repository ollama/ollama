import { visit } from "unist-util-visit";
import type { Root, RootContent } from "mdast";

export default function remarkMyDelimiter() {
  return (tree: Root) => {
    // First pass: convert citations to nodes
    visit(tree, "text", (node, index, parent) => {
      // Match generic and line-range citations in document order.
      const regex = /【(\d+)†(?:L(\d+)-L(\d+)|[^【】]*)】/g;
      let match;
      let last = 0;
      const pieces: RootContent[] = [];

      while ((match = regex.exec(node.value))) {
        // text before the delimiter
        if (match.index > last) {
          pieces.push({
            type: "text",
            value: node.value.slice(last, match.index),
          });
        }
        // the delimited content → new custom node
        pieces.push({
          // @ts-expect-error: custom type
          type: "custom-citation" as const,
          data: {
            // tell rehype/rehype-react to render <Citation>
            hName: "ol-citation",
            hProperties: {
              cursor: match[1],
              ...(match[2] !== undefined
                ? { start: match[2], end: match[3] }
                : {}),
            },
          },
        });
        last = match.index + match[0].length;
      }

      if (last < node.value.length) {
        pieces.push({ type: "text", value: node.value.slice(last) });
      }

      if (pieces.length) {
        parent?.children?.splice(index ?? 0, 1, ...pieces);
        return (index ?? 0) + pieces.length;
      }
    });

    // Second pass: remove adjacent duplicate citations
    visit(tree, (node, index, parent) => {
      if (
        parent &&
        parent.children &&
        index !== null &&
        index !== undefined &&
        index > 0
      ) {
        const currentNode = node as any;
        const prevNode = parent.children[index - 1] as any;

        // Check if both nodes are citations with the same cursor
        if (
          currentNode.type === "custom-citation" &&
          prevNode.type === "custom-citation" &&
          currentNode.data?.hProperties?.cursor ===
            prevNode.data?.hProperties?.cursor
        ) {
          // Remove the current duplicate citation
          parent.children.splice(index, 1);
          return index;
        }
      }
    });
  };
}
