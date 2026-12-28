import { describe, it, expect } from "vitest";
import { menuPosition } from "./menuPosition";

describe("desktop composer menus", () => {
  const button = { top: 398, bottom: 434, left: 960, right: 1100 };
  const composer = { top: 320, bottom: 448, left: 410, right: 1140 };
  it("uses the available space below a centered prompt without covering text", () => {
    expect(
      menuPosition(button, composer, 368, { width: 1343, height: 800 }),
    ).toEqual({
      side: "bottom",
      left: "-228px",
      top: "58px",
      bottom: "auto",
      maxHeight: "332px",
    });
  });
  it("reserves the toolbar above the prompt and respects narrow window edges", () => {
    expect(
      menuPosition(button, composer, 368, { width: 1090, height: 660 }),
    ).toEqual({
      side: "top",
      left: "-250px",
      top: "auto",
      bottom: "122px",
      maxHeight: "248px",
    });
  });
  it("keeps every composer menu inside the chat when the sidebar reappears", () => {
    const area = { left: 264, top: 52, width: 556, height: 610 };
    const composer = { left: 288, top: 251, right: 796, bottom: 375 };
    for (const [left, width] of [
      [510, 336],
      [395, 176],
      [572, 368],
      [323, 320],
    ]) {
      const anchor = { left, right: left + 44, top: 327, bottom: 364 };
      const pos = menuPosition(anchor, composer, width, area);
      const x = left + parseFloat(pos.left);
      expect(x).toBeGreaterThanOrEqual(area.left + 12);
      expect(x + width).toBeLessThanOrEqual(area.left + area.width - 12);
    }
  });
  it("keeps context and reasoning controls visible above a tall draft", () => {
    expect(
      menuPosition(
        { left: 510, right: 553, top: 472, bottom: 508 },
        { left: 288, right: 796, top: 251, bottom: 519 },
        336,
        { left: 264, top: 52, width: 556, height: 610 },
      ),
    ).toMatchObject({ side: "top", maxHeight: "372px", bottom: "44px" });
  });
  it("opens the new project's preview below the folder button", () => {
    const folder = { top: 456, bottom: 488, left: 410, right: 585 };
    expect(
      menuPosition(folder, composer, 288, { width: 1343, height: 732 }),
    ).toMatchObject({
      side: "bottom",
      top: `${folder.bottom - folder.top + 8}px`,
      maxHeight: "224px",
    });
    expect(
      menuPosition(folder, composer, 288, { width: 1343, height: 660 }),
    ).toMatchObject({
      side: "top",
      bottom: "176px",
      maxHeight: "248px",
    });
  });
  it("keeps the existing project's menu above its button and editor", () => {
    const folder = { top: 470, bottom: 502, left: 410, right: 585 };
    expect(
      menuPosition(folder, { ...composer, top: 510, bottom: 640 }, 288, {
        width: 1080,
        height: 660,
      }),
    ).toMatchObject({
      side: "top",
      bottom: `${folder.bottom - folder.top + 8}px`,
      maxHeight: "372px",
    });
  });
  it("aligns slash completions to the left edge of the editor", () => {
    const rect = { top: 510, bottom: 650, left: 5, right: 704 };
    const shortcut = { top: 590, bottom: 630, left: 70, right: 110 };
    expect(
      menuPosition(shortcut, rect, 320, { width: 740, height: 660 }, true),
    ).toMatchObject({
      side: "top",
      left: "-58px",
      maxHeight: "372px",
    });
  });
});
