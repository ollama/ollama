import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SidebarLayout } from "./layout";

describe("SidebarLayout", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("keeps the macOS title offset in step with the sidebar transition", () => {
    vi.stubGlobal("window", { OLLAMA_PLATFORM: "darwin" });

    const queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    const html = renderToStaticMarkup(
      <QueryClientProvider client={queryClient}>
        <SidebarLayout title="Connect your apps" sidebar={<nav />}>
          <div />
        </SidebarLayout>
      </QueryClientProvider>,
    );

    expect(html).toContain("pl-36");
    expect(html).toContain("transition-[padding-left]");
    expect(html).toContain("duration-300");
  });
});
