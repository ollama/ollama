import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPage } from "./page.js";

const vite = await loadPage();

test("hotkeys work with keyboard layouts that have no Latin letters", async () => {
  const { hotkey } = await vite.ssrLoadModule("/src/hotkey.ts");
  for (const [layout, key, code, want] of [
    ["Russian", "т", "KeyN", "n"],
    ["Russian with Shift", "Т", "KeyN", "n"],
    ["Russian", "б", "Comma", ","],
    ["Greek", "κ", "KeyK", "k"],
    ["Hebrew", "מ", "KeyN", "n"],
    ["Arabic", "ى", "KeyN", "n"],
    ["Arabic", "Unidentified", "KeyB", "b"],
    ["Persian", "۱", "Digit1", "1"],
    ["Thai", "ื", "KeyN", "n"],
    ["English", "N", "KeyN", "n"],
    ["English", "Enter", "Enter", "enter"],
    ["French", "a", "KeyQ", "a"],
    ["French", "é", "Digit2", "é"],
    ["German", "ü", "BracketLeft", "ü"],
  ]) {
    assert.equal(hotkey({ key, code }), want, `${key} on ${layout}`);
  }
});
