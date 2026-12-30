import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { build } from "vite";
import assert from "node:assert/strict";
import { test } from "node:test";
import { appLicenses } from "../licenses/index.js";

test("collects the bundled packages and requires their full license texts", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "app-licenses-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const parent = join(root, "node_modules/@example/ui");
  const child = join(parent, "node_modules/child");
  mkdirSync(child, { recursive: true });
  writeFileSync(
    join(parent, "package.json"),
    '{"name":"@example/ui","version":"1.0.0"}',
  );
  writeFileSync(
    join(parent, "index.js"),
    'import "./node_modules/child/index.js"; console.log("ui")',
  );
  writeFileSync(join(parent, "LICENSE.md"), "Shared license");
  writeFileSync(
    join(child, "package.json"),
    '{"name":"child","version":"2.0.0","license":"MIT"}',
  );
  writeFileSync(join(child, "index.js"), 'console.log("child")');
  writeFileSync(join(child, "NOTICE"), "Child notice");

  const generate = () =>
    build({
      root,
      configFile: false,
      logLevel: "silent",
      plugins: [appLicenses()],
      build: { rolldownOptions: { input: join(parent, "index.js") } },
    });
  await assert.rejects(generate(), /Missing license for child@2\.0\.0/);
  writeFileSync(join(child, "license-MIT.txt"), "Shared license");
  await generate();
  const notices = () => readFileSync(join(root, ".vite/APP_LICENSE"), "utf8");
  assert.ok(
    notices().includes("child@2.0.0\n\nShared license\n\nChild notice"),
  );
  assert.ok(notices().includes("The Inter Project Authors"));
  assert.ok(notices().includes("KaTeX fonts"));

  // Group identical texts only when the accompanying notices also match.
  rmSync(join(child, "NOTICE"));
  await generate();
  assert.ok(
    notices().startsWith("@example/ui@1.0.0\nchild@2.0.0\n\nShared license\n"),
  );
});

test("includes the app's bundled and inlined stylesheets in APP_LICENSE", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "app-licenses-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  await build({ logLevel: "silent", build: { outDir: join(root, "dist") } });

  const notices = readFileSync(join(root, ".vite/APP_LICENSE"), "utf8");
  assert.match(notices, /^katex@/m);
  assert.match(notices, /^tailwindcss@/m);
});
