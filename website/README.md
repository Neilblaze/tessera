# tessera website

The landing page served at https://neilblaze.github.io/tessera/, with the mkdocs site
under `/tessera/docs/`. React and Vite, no UI libraries.

```bash
npm ci            # install
npm run dev       # dev server at http://localhost:5173/tessera/
npm run build     # typecheck, then build into dist/
npm run preview   # serve dist/ at http://localhost:4173/tessera/
```

The docs links point at `/tessera/docs/`, which mkdocs builds, not Vite. Run
`uv run mkdocs build` in the repository root and both servers serve that build there, as
Pages does once deployed. Without it they answer with a note saying so.

The GitHub link in the header shows the repository's stars. The docs workflow counts them
into `VITE_STARS` before it builds, and the page refreshes the count from the GitHub API at
most once an hour per visitor. While the repository is private the API has no count to
give, so the link shows the mark alone. To see a number locally, run
`VITE_STARS=$(gh api repos/Neilblaze/tessera --jq .stargazers_count) npm run dev`.

The page opens in light. The header toggle switches to a graphite dark and remembers
the choice. Add `?theme=light` or `?theme=dark` to the URL to force a theme, which
beats the saved choice. Handy for screenshots.

## Where things are

- `src/content.ts`: every word and link on the page, in one typed module.
- `src/data/metrics.ts`: the numbers the charts draw, counted from the repository, with
  where each one came from.
- `src/math/tex.mjs`: every formula on the page as TeX. The `tex` plugin in
  `vite.config.ts` typesets them with KaTeX while the site builds, so the browser gets
  finished markup and the fonts, and no TeX engine. `\htmlClass{x x-key}` marks a symbol
  the glossary lights, `\htmlClass{slot slot-key}` a value the page fills in.
- `src/components/`: one file per section. `brand.tsx` has the mark, `glyphs.tsx` the
  grader drawings, and `ui.tsx` the icons, file marks, section head and copyable command.
- `src/lib/`: the theme toggle, the scroll reveal, motion helpers, the highlighter, and
  two canvases. `field.ts` is the tumbling blocks behind the hero, `glyphs.ts` the mosaic
  the footer signs off with.
- `src/styles/site.css`: tokens for both themes (the figure kit's tokens are warmed to
  match there too), then the sections in page order.
- `src/figures/`: the three figures, drawn with the Anatomy kit in `figures/kit/`
  (MIT, see its LICENSE). Don't edit the kit.
- `public/`: the favicons, the web manifest and `og.png`, the 1200 by 630 share card.

## The mark

A tessera is the small cube a mosaic is laid from, so the mark is one: three rhombic
tiles in the projection the figures use, the top lit in the accent. Tiled across a plane
it becomes the tumbling blocks behind the hero. The face paths live in `brand.tsx`, with
a small cut that has wider grout for 16px. `docs/assets/logo.svg` is the same mark for
light grounds, `logo-inverse.svg` for dark ones and the docs header.

## Type

Archivo, set semi-expanded, for headings, Cormorant italic for the second voice, Geist
Pixel for text and labels, and Geist Mono for code. All are OFL and load from fontsource,
so nothing is fetched from a third party. The docs share the headings, the italic and the
labels, self-hosted from `docs/assets/fonts`, but set their longer prose in Geist, where
Geist Pixel would leave inline code hard to tell from the words around it.

## Motion

Every loop stops off screen and in a hidden tab, and reduced motion gets still frames and
no entrance. The pipeline sticks only where the window is at least 1024 by 680, and reads
as a plain column below that.

## Licenses

`npm run build` writes `dist/licenses.md` with the license of every bundled package and
of the code the source carries, the figure kit. The footer links to it.

The docs workflow in `.github/workflows/docs.yml` builds this folder and puts it at the
root of the Pages site, with the mkdocs build under `docs/`.
