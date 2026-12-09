import "@fontsource-variable/archivo/standard.css";
import "@fontsource-variable/cormorant/wght-italic.css";
import "@fontsource-variable/geist-mono";
import "@fontsource/geist-pixel";
import "katex/dist/katex.min.css";
import "./figures/kit/iso.css";
import "./styles/site.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";

const theme = document.documentElement.dataset.theme === "dark" ? "#181817" : "#faf9f7";
document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]').forEach((m) => (m.content = theme));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
