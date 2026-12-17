import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The app serves the built page from the binary. In development, `npm run
// dev` serves it with hot reload, to the app (go run ./app/cmd/app -dev) or
// to any browser, where src/dev/fake.ts stands in for Go.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, strictPort: true },
  build: { target: "safari16" },
});
