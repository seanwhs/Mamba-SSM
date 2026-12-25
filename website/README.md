# The Portal — Mamba in Depth

React 19 + Vite 7 + TypeScript + Tailwind CSS + React Router DOM v7 +
React Three Fiber/drei. Everything is static and client-side: readers with search
and rigor modes, the embedded MambaLab app, a 3D game, an IndexedDB library, a
localStorage mastery tracker, and printable worksheets.

## Commands

```bash
npm ci
npm run dev          # local dev server
npm run build        # vite build + postbuild (404.html + .nojekyll)
npm run typecheck
VITE_BASE=/mamba-ssm-academy/ npm run build && npx serve dist -s
# ^ local rehearsal of GitHub Pages subpath conditions
```

## Routes

`/` home · `/book` · `/workbook` · `/tutorials` (+ `/tutorials/:slug`) ·
`/student-guide` · `/live-demo` (embedded app: reset, view source, tutorial link,
full-screen) · `/game` (Stateflow Defender, lazy-loaded chunk) · `/library`
(IndexedDB uploads + JSON manifest export/import) · `/progress` (mastery tracker:
export/import/reset) · `/worksheets` (print + JSON/CSV problem-bank export) · `/about`.

## Pages base path (GitHub Pages)

- `vite.config.ts`: `const base = process.env.VITE_BASE ?? "/";`
- `src/main.tsx`: `<BrowserRouter basename={import.meta.env.BASE_URL}>`
- `scripts/postbuild.mjs`: copies `dist/index.html → dist/404.html`, writes `.nojekyll`.
- CI sets `VITE_BASE: /<repo>/`; never hard-code `/assets/...` anywhere.

## Content pipeline

`public/content/` holds the course markdown (books, tutorials, guides) — the same
sources that generate the print documents. Block conventions (`:::fourq`,
`:::keyconcept`, `:::lab`, `:::rigor`) are rendered by `src/lib/content.ts` and
filtered by the persisted rigor mode (`src/lib/rigor.tsx`).

## Local data

- Mastery tracker: `localStorage` key `ssm-academy/progress/v1`
  (logic in `src/lib/tracker-core.js`, exercised by the repo checks).
- Library: IndexedDB `ssm-academy-library` (adapter in `src/lib/library-db.js`).

## Downloads

`public/downloads/` ships the print deliverables (books, deck, guides) so the
deployed site is self-contained — no external file hosting.
