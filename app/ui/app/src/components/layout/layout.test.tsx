import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sidebarWidth } from "@/lib/historyView";
import { SidebarLayout } from "./layout";

describe("SidebarLayout", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("leaves room for macOS window controls and chat shortcuts in compact windows", () => {
    vi.stubGlobal("window", { OLLAMA_PLATFORM: "darwin", innerWidth: 700 });

    const html = renderToStaticMarkup(
      <SidebarLayout title="Connect your apps" sidebar={<nav />}>
        <div />
      </SidebarLayout>,
    );

    expect(html).toContain('data-traffic-lights="true"');
    expect(html).toContain('aria-label="Show sidebar"');
    expect(html).not.toContain("<nav");
    expect(html).not.toContain('aria-label="Close sidebar"');
  });

  it("exposes a keyboard separator and reserves enough space for the composer", () => {
    vi.stubGlobal("window", { OLLAMA_PLATFORM: "darwin", innerWidth: 820 });
    const html = renderToStaticMarkup(
      <SidebarLayout
        title="Test"
        sidebar={<nav />}
        sidebarWidth={420}
        onResize={() => {}}
      />,
    );
    expect(html).toContain('role="separator"');
    expect(html).toContain('aria-valuenow="340"');
    expect(html).toContain('aria-valuemax="340"');
    expect(sidebarWidth(420, 1220)).toBe(420);
    expect(sidebarWidth(100, 980)).toBe(220);
    expect(sidebarWidth(650, 1200)).toBe(480);
  });

  it("shows chat history by default when space permits", () => {
    vi.stubGlobal("window", { OLLAMA_PLATFORM: "darwin", innerWidth: 1200 });
    const html = renderToStaticMarkup(
      <SidebarLayout title="Settings" sidebar={<nav>History</nav>}>
        <div />
      </SidebarLayout>,
    );
    expect(html).toContain('aria-label="Hide sidebar"');
    expect(html).toContain("<nav>History</nav>");
    expect(html).not.toContain('aria-label="Close sidebar"');
    expect(html).not.toContain(" inert=");
  });
});
