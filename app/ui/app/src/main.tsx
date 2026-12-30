import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { showScrollBars } from "./scrollbars";
import { boot } from "./store";
import "./index.css";

// A key an input method used, such as the Return that chooses a word in
// Japanese, is only for the text. WebKit says so by its code alone, as it
// comes once the word is in.
window.addEventListener(
  "keydown",
  (e) => {
    if (e.isComposing || e.keyCode === 229) e.stopImmediatePropagation();
  },
  true,
);

boot();
showScrollBars();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
