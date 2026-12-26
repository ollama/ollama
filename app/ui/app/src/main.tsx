import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { showScrollBars } from "./scrollbars";
import { boot } from "./store";
import "./index.css";

boot();
showScrollBars();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
