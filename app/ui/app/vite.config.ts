import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { appLicenses } from "./licenses/index.js";

// KaTeX's fonts come in three forms. Both windows read woff2, so the page
// has only those.
const woff2: Plugin = {
  name: "woff2",
  enforce: "pre",
  transform: (css, id) =>
    id.includes("katex.min.css")
      ? css.replace(/,url\([^)]*\.(woff|ttf)\) format\("[a-z]*"\)/g, "")
      : undefined,
};

// The app serves the built page from the binary. In development, `npm run
// dev` serves it with hot reload, to the app (go run ./app/cmd/app -dev) or
// to any browser, where src/dev/fake.ts stands in for Go.
export default defineConfig({
  plugins: [woff2, react(), tailwindcss(), appLicenses()],
  server: { port: 5173, strictPort: true },
  build: { target: "safari16" },
});
