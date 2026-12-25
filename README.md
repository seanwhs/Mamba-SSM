# mamba-ssm-academy

**Mamba in Depth — State Space Models from First Principles to Production**
*The SSM Deep-Dive Series · Draft Edition · Sean Wong*

A complete, FOSS learning ecosystem for the Mamba family of selective state space
models — Mamba-1 (S6), Mamba-2 (State Space Duality), and Mamba-3 (exponential-
trapezoidal discretization, rotary complex state, MIMO) — packaged as a monorepo that
publishes straight to **GitHub Pages**.

```
mamba-ssm-academy/
├── README.md            ← you are here
├── LICENSE              ← MIT (code) + CC BY-SA 4.0 (text/diagrams/decks)
├── THIRD_PARTY_NOTICES.md
├── app/                 # MambaLab — the interactive reference application
├── books/               # main-book + companion-workbook (.docx/.pdf)
├── training/            # slide-deck (.pptx/.pdf), trainer-guide, student-guide
├── tutorials/           # 8-part build-it-yourself series (part-00 … part-07)
├── website/             # the learning portal (React 19 + Vite + TS + Tailwind)
│   └── public/          # content markdown, built app bundle, downloads
├── tools/               # series bible + verification checks (run-checks.sh)
└── .github/workflows/   # deploy-pages.yml — build app → build site → checks → Pages
```

## Quick start

```bash
# 1. Run MambaLab locally (http://localhost:5173)
cd app && npm ci && npm test && npm run dev

# 2. Run the portal (http://localhost:5174)
cd website && npm ci && npm run dev

# 3. Full verification suite (what CI runs)
cd website && npm run build && cd ..
bash tools/run-checks.sh --dist website/dist
```

## Deploy to GitHub Pages

1. Push this repository to GitHub (any user/org).
2. **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Push to `main`. The workflow (`deploy-pages.yml`) will:
   - `npm ci` both packages (Node 22, npm cache keyed on both lockfiles),
   - run the app's tests, build `app/` (base `./`), copy it into `website/public/app/`,
   - build `website/` with `VITE_BASE: /${{ github.event.repository.name }}/`,
   - run `tools/run-checks.sh --dist website/dist` (a failing check blocks deploy),
   - upload `website/dist` and deploy it.

Local rehearsal of Pages conditions:

```bash
cd website
VITE_BASE=/mamba-ssm-academy/ npm run build
npx serve dist -s     # then open http://localhost:3000/mamba-ssm-academy/
```

Guarantees implemented for Pages: `vite.config.ts` reads
`process.env.VITE_BASE ?? "/"`; the router uses
`<BrowserRouter basename={import.meta.env.BASE_URL}>`; no hard-coded `/assets` paths
anywhere (the embedded app uses `base: "./"`); `dist/index.html` is copied to
`dist/404.html` on build; `.nojekyll` is emitted.

## What's inside

- **Main Book** (books/) — 8 chapters + appendices, from the quadratic wall to
  production hybrids; every mechanism demonstrated with code from MambaLab.
- **Companion Workbook** (books/) — labs L1–L8, debugging challenges, rubric, and
  complete worked answer keys.
- **Tutorial series** (tutorials/) — Parts 0–7 that build MambaLab from an empty
  folder, each step in the Target → Concept → Implementation → Verification rhythm,
  with status banners.
- **Slide deck + trainer/student guides** (training/) — 46 widescreen slides with
  speaker notes and lab-transition cues; run-of-show for a 2-day workshop and a
  6-week cohort.
- **MambaLab** (app/) — Discretization Studio, Duality Lab, Selectivity Playground,
  SSD Chunk Visualizer, Mamba-3 Mechanics, Recall Arena (with four tiny trained
  models; weights produced by `app/tools/train_recall.py`, NumPy, dev-time only).
- **Portal** (website/) — online readers with search + rigor modes, embedded app
  (`/live-demo`, sandboxed), the Stateflow Defender 3D game, an IndexedDB content
  library, a localStorage mastery tracker, and printable worksheets with JSON/CSV
  problem-bank export.

## Verification checks (tools/checks/)

`bash tools/run-checks.sh [--dist website/dist]` runs: artifact audit · FOSS license
audit (against both lockfiles) · bundle budget (gzip) · offline-fallback scan ·
localStorage round-trip · keyboard/ARIA audit · embedded-app smoke test · simulation
smoke tests (duality, chunk invariance, RoPE-trick equivalence, trained-model replay).
Every check prints PASS/FAIL with a pass condition; CI fails the deploy on FAIL.

## License and attribution

Code: **MIT**. Curriculum text, diagrams, and decks: **CC BY-SA 4.0**.
All dependencies are FOSS — see `THIRD_PARTY_NOTICES.md` for the full attribution
list, including the upstream research repositories this curriculum draws on.
Claims from the Mamba-3 paper are cited as the paper's claims; every toy-model
number in these materials is illustrative modeling on synthetic data, labeled as
such.
