import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { normalizePath } from "vite";

const licenseFile =
  /^(licen[cs]e|copying|ofl)(-[\w-]+)?(\.(txt|md|rst|mit|bsd))?$/i;
const noticeFile =
  /^(notices?|copyright(notice)?|third[-_ ]?party[-_ ]?notices?(text)?)(\.(txt|md|rst))?$/i;

function packageLicense(dir) {
  const { name, version, license } = JSON.parse(
    readFileSync(join(dir, "package.json"), "utf8"),
  );
  const files = readdirSync(dir).sort();
  const licenses = files
    .filter((file) => licenseFile.test(file))
    .map((file) => join(dir, file));
  const label = name + "@" + version;

  // Both packages omit their monorepo's shared license from the npm tarball.
  // https://github.com/remarkjs/remark-math/blob/main/license
  if (
    !licenses.length &&
    license === "MIT" &&
    ["remark-math", "rehype-katex"].includes(name)
  ) {
    licenses.push(new URL("./remark-math.txt", import.meta.url));
  }
  if (!licenses.length) throw new Error("Missing license for " + label);

  const notices = files
    .filter((file) => noticeFile.test(file))
    .map((file) => join(dir, file));
  const text = [...licenses, ...notices]
    .map((file) => {
      const contents = readFileSync(file, "utf8").trim();
      if (!contents) throw new Error("Empty " + file + " for " + label);
      return contents;
    })
    .join("\n\n");
  return { label, text };
}

/** @returns {import("vite").Plugin} */
export function appLicenses() {
  return {
    name: "ollama-app-licenses",
    apply: "build",
    writeBundle({ dir }, bundle) {
      const dirs = new Set();
      function collect(id) {
        if (id.startsWith("\0")) return;
        // Use the innermost package so nested versions keep their own notices.
        const match = normalizePath(id).match(
          /^(.*\/node_modules\/(?:@[^/]+\/)?[^/]+)\//,
        );
        if (match) dirs.add(match[1]);
      }
      for (const file of Object.values(bundle)) {
        if (file.type === "chunk") Object.keys(file.modules).forEach(collect);
      }
      if (!dirs.size)
        throw new Error("No bundled packages found for APP_LICENSE");
      for (const id of this.getModuleIds()) {
        if (!id.endsWith(".css")) continue;
        collect(id);
        // Tailwind inlines its stylesheet into src/index.css before bundling.
        if (normalizePath(id).endsWith("/src/index.css"))
          collect(fileURLToPath(import.meta.resolve("tailwindcss/index.css")));
      }

      const notices = new Map();
      for (const dir of [...dirs].sort()) {
        const { label, text } = packageLicense(dir);
        const names = notices.get(text) ?? [];
        if (!names.includes(label)) names.push(label);
        notices.set(text, names);
      }
      const entries = [...notices].map(
        ([text, names]) => names.join("\n") + "\n\n" + text,
      );
      // The KaTeX fonts and the app's modified Inter fonts share the OFL.
      entries.push(
        readFileSync(
          new URL("./katex-fonts.txt", import.meta.url),
          "utf8",
        ).trim(),
      );
      entries.push(
        "Ollama and Ollama Mono fonts\n\n" +
          readFileSync(
            new URL("../src/fonts/OFL.txt", import.meta.url),
            "utf8",
          ).trim(),
      );

      // Go embeds all of dist. Keep this packaging input beside it.
      const out = resolve(dir, "../.vite");
      mkdirSync(out, { recursive: true });
      writeFileSync(join(out, "APP_LICENSE"), entries.join("\n\n\n") + "\n");
    },
  };
}
