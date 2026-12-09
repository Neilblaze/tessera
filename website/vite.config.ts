import react from "@vitejs/plugin-react";
import katex from "katex";
import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { defineConfig, type Connect, type Plugin } from "vite";

const TEX = fileURLToPath(new URL("./src/math/tex.mjs", import.meta.url));
const ID = "virtual:tex";

type Source = { tex: string; display?: boolean };

function tex(): Plugin {
  return {
    name: "tessera-tex",
    enforce: "pre",
    resolveId: (id) => (id === ID ? `\0${ID}` : undefined),
    async load(id) {
      if (id !== `\0${ID}`) return;
      this.addWatchFile(TEX);
      const mod = (await import(`${pathToFileURL(TEX).href}?t=${Date.now()}`)) as { FORMULAS: Record<string, Source> };
      const out: Record<string, string> = {};
      for (const [key, src] of Object.entries(mod.FORMULAS)) {
        out[key] = katex.renderToString(src.tex, {
          displayMode: src.display ?? false,
          output: "htmlAndMathml",
          throwOnError: true,
          strict: "ignore",
          trust: (ctx) => ctx.command === "\\htmlClass",
        });
      }
      return `export default ${JSON.stringify(out)};`;
    },
    handleHotUpdate({ file, server }) {
      if (file !== TEX) return;
      const mod = server.moduleGraph.getModuleById(`\0${ID}`);
      if (mod) server.moduleGraph.invalidateModule(mod);
      server.ws.send({ type: "full-reload" });
      return [];
    },
    transform(code, id) {
      if (!id.includes("katex") || !id.split("?")[0].endsWith(".css")) return;
      return code
        .replace(/,url\([^)]+\.woff\) format\("woff"\),url\([^)]+\.ttf\) format\("truetype"\)/g, "")
        .replace(/font-display:block/g, "font-display:swap");
    },
  };
}

const VENDORED = [
  {
    name: "Anatomy figure kit",
    use: "The isometric drawings, in src/figures/kit.",
    license: "./src/figures/kit/LICENSE",
  },
];

function notices(): Plugin {
  return {
    name: "tessera-notices",
    apply: "build",
    generateBundle: {
      order: "post",
      handler(_, bundle) {
        const file = bundle["licenses.md"];
        if (!file || file.type !== "asset") return;
        const more = VENDORED.map((v) => {
          const text = readFileSync(fileURLToPath(new URL(v.license, import.meta.url)), "utf8").trim();
          return `## ${v.name} (MIT)\n\n${v.use}\n\n${text}`;
        }).join("\n\n");
        file.source = `${String(file.source).trim()}\n\nThe source also carries this code:\n\n${more}\n`;
      },
    },
  };
}

// served from https://neilblaze.github.io/tessera/, with the docs under /tessera/docs/
const BASE = "/tessera/";
const SITE = fileURLToPath(new URL("../site/", import.meta.url));
const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".xml": "application/xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
};

/** Serves the mkdocs build in ../site under /docs/ locally, where the deployed site has it. */
function docs(): Plugin {
  const prefix = `${BASE}docs`;
  const serve: Connect.NextHandleFunction = (req, res, next) => {
    if (req.method !== "GET" && req.method !== "HEAD") return next();
    const url = new URL(req.url ?? "/", "http://localhost");
    let path: string;
    try {
      path = decodeURIComponent(url.pathname);
    } catch {
      return next();
    }
    if (path !== prefix && !path.startsWith(`${prefix}/`)) return next();
    const send = (status: number, file: string) => {
      res.statusCode = status;
      res.setHeader("Content-Type", TYPES[extname(file)] ?? "application/octet-stream");
      res.setHeader("Cache-Control", "no-cache");
      if (req.method === "HEAD") return res.end();
      createReadStream(file)
        .on("error", () => res.destroy())
        .pipe(res);
    };
    if (!existsSync(join(SITE, "index.html"))) {
      res.statusCode = 404;
      res.setHeader("Content-Type", "text/html; charset=utf-8");
      return res.end(
        "<!doctype html><title>Docs not built</title><body style=\"font:16px/1.5 system-ui;margin:3rem\">" +
        "<p>The docs aren't built yet. Run <code>uv run mkdocs build</code> in the repository root, then reload.</p>",
      );
    }
    const file = resolve(SITE, `.${path.slice(prefix.length)}`);
    // nothing outside the build, however the path is spelled
    if (file !== SITE.slice(0, -1) && !file.startsWith(SITE)) return next();
    const stat = statSync(file, { throwIfNoEntry: false });
    if (stat?.isDirectory()) {
      // as Pages does, so the build's relative links resolve against the folder
      if (!url.pathname.endsWith("/")) {
        res.statusCode = 301;
        res.setHeader("Location", `${url.pathname}/${url.search}`);
        return res.end();
      }
      const index = join(file, "index.html");
      return existsSync(index) ? send(200, index) : send(404, join(SITE, "404.html"));
    }
    send(stat?.isFile() ? 200 : 404, stat?.isFile() ? file : join(SITE, "404.html"));
  };
  return {
    name: "tessera-docs",
    configureServer: (server) => void server.middlewares.use(serve),
    configurePreviewServer: (server) => void server.middlewares.use(serve),
  };
}

export default defineConfig({
  base: BASE,
  plugins: [react(), tex(), notices(), docs()],
  build: { target: "es2022", sourcemap: false, license: { fileName: "licenses.md" } },
});
