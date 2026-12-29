import { describe, it, expect } from "vitest";
import { Model } from "@/gotypes";
import { catalogRows, installedRows } from "./modelCatalog";
import "@/api";

describe("model catalog", () => {
  const local = Object.assign(
    new Model({ model: "gemma4:e2b-mlx", digest: "one" }),
    {
      size: 3200000000,
      capabilities: ["completion", "vision", "audio", "tools", "thinking"],
    },
  );
  const featured = new Model({ model: "glm:cloud" });
  const cloud = Object.assign(
    new Model({ model: "glm:cloud", digest: "cloud" }),
    { capabilities: ["tools"] },
  );
  const alias = Object.assign(new Model({ model: "custom", digest: "other" }), {
    remote: true,
  });
  const models = [local, featured, alias, new Model({ model: "small" })];
  it("combines inventory search with source and capability filters", () => {
    const voice = Object.assign(
      new Model({ model: "reader", digest: "audio" }),
      { capabilities: ["speech"], chat: false },
    );
    const rows = [local, voice, cloud, alias];
    const running = [{ name: "reader:latest", size: 500 }];
    expect(installedRows(rows, running, "", "running", "speech")).toEqual([
      voice,
    ]);
    expect(installedRows(rows, running, "", "cloud", "tools")).toEqual([cloud]);
    expect(installedRows(rows, running, "", "cloud", "")).toEqual([
      cloud,
      alias,
    ]);
    expect(installedRows(rows, running, "Reasoning", "local", "audio")).toEqual(
      [local],
    );
    expect(installedRows(rows, undefined, "", "running", "")).toEqual([]);
  });
  it("uses the account's metadata without duplicating a recommendation", () => {
    const rows = catalogRows(models, [cloud], [], "", "Cloud", "");
    expect(rows.map((r) => r.model.model)).toEqual(["glm:cloud", "custom"]);
    expect(rows[0].hint).toContain("Tools");
    expect(rows[0].installed).toBe(false);
  });
  it("filters by installed, audio and tools using the model inventory", () => {
    const installed = catalogRows(
      models,
      [cloud],
      [],
      "",
      "Installed",
      "audio",
    );
    expect(installed).toHaveLength(1);
    expect(installed[0].hint).toContain("3.2 GB");
    expect(
      catalogRows(models, [cloud], [], "GlM", "All", "tools")[0]?.model.model,
    ).toBe("glm:cloud");
    expect(
      catalogRows(models, [cloud], [], "", "Cloud", "vision"),
    ).toHaveLength(0);
  });
  it("finds tagged cloud variants once with either spelling and keeps their context", () => {
    const name = "gemma4:31b-cloud";
    const canonical = "gemma4:31b:cloud";
    const model = Object.assign(new Model({ model: name }), {
      capabilities: ["completion", "vision", "tools"],
    });
    for (const search of [name, canonical]) {
      const rows = catalogRows(
        [new Model({ model: canonical })],
        [model],
        [{ model: canonical, description: "", context_length: 262144 }],
        search,
        "Cloud",
        "tools",
      );
      expect(rows).toHaveLength(1);
      expect(rows[0].model.model).toBe(name);
      expect(rows[0].hint).toContain("256K context");
      expect(rows[0].hint).toContain("Vision");
    }
  });
  it("shows a loaded model's actual window without confusing local and cloud tags", () => {
    const installed = new Model({ model: "sample", digest: "downloaded" });
    const remote = new Model({ model: "sample:cloud" });
    const rows = catalogRows(
      [installed, remote],
      [],
      [{ model: "sample", description: "", context_length: 131072 }],
      "",
      "All",
      "",
      [{ name: "sample:latest", size: 3000000000, context_length: 8192 }],
    );
    expect(rows[0].hint).toBe("In memory · 8K context");
    expect(rows[1].hint).toBe("Cloud");
  });

  it("shows the selected local model's next context even if a different size is loaded", () => {
    const rows = catalogRows(
      [local],
      [],
      [],
      "",
      "All",
      "",
      [{ name: local.model, size: 20, context_length: 32768 }],
      {
        name: local.model,
        details: { capabilities: [], maximum: 65536 },
        contextLength: 8192,
      },
    );
    expect(rows[0].hint).toContain("8K context");
  });
  it("shows a cloud tag's inspected context and tools when omitted from recommendations", () => {
    const name = "gemma4:31b-cloud";
    const rows = catalogRows(
      [new Model({ model: name })],
      [],
      [],
      "",
      "Cloud",
      "tools",
      undefined,
      {
        name,
        details: {
          capabilities: ["completion", "tools", "vision"],
          maximum: 262144,
        },
      },
    );
    expect(rows[0].hint).toBe("Cloud · 256K context · Tools · Vision");
  });
  it("recognizes source suffixes, including tagged cloud models", () => {
    expect(new Model({ model: "name:8b-cloud" }).isCloud()).toBe(true);
    expect(new Model({ model: "my-cloud" }).isCloud()).toBe(false);
    expect(new Model({ model: "registry:5000/my-cloud" }).isCloud()).toBe(
      false,
    );
    expect(new Model({ model: "cloudy" }).isCloud()).toBe(false);
  });
});
