import "@/api";
import { Model } from "@/gotypes";
import { formatModelSize } from "@/utils/modelSize";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ModelList } from "./ModelPicker";

describe("formatModelSize", () => {
  it("formats byte sizes consistently across units and rounding boundaries", () => {
    expect(formatModelSize(512)).toBe("512 B");
    expect(formatModelSize(4200)).toBe("4.2 KB");
    expect(formatModelSize(725486320)).toBe("725 MB");
    expect(formatModelSize(5000000000)).toBe("5 GB");
    expect(formatModelSize(5040000000)).toBe("5 GB");
    expect(formatModelSize(5225388164)).toBe("5.2 GB");
    expect(formatModelSize(9960000000)).toBe("10 GB");
    expect(formatModelSize(14800000000)).toBe("14 GB");
    expect(formatModelSize(1200000000000)).toBe("1.2 TB");
  });
});

describe("ModelList", () => {
  it("renders file size only for downloaded local models", () => {
    const localModel = new Model({ model: "qwen3:8b", digest: "sha256:aaa" });
    localModel.size = 5225388164;

    const undownloadedModel = new Model({ model: "gemma3:4b" });

    const cloudModel = new Model({
      model: "gpt-oss:120b-cloud",
      digest: "sha256:cloud",
    });
    cloudModel.size = 400;

    const html = renderToStaticMarkup(
      <ModelList
        models={[localModel, undownloadedModel, cloudModel]}
        selectedModel={localModel}
        onModelSelect={vi.fn()}
        cloudDisabled={false}
        isOpen={true}
      />,
    );

    expect(html).toContain("5.2 GB");
    expect(html).not.toContain("400 B");
  });
});
