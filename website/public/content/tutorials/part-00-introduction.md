# Part 0 — Orientation & Workspace Setup

> **Status: Completed — workspace verified | Active: none | Next: Part 1 (the numeric core)**

**Series:** MambaLab — building the interactive SSM explorer
**Time:** 45–60 minutes · **Prereqs:** none beyond a laptop (`badge: node-basic` recommended)
**You will build:** nothing yet — you will *verify* everything, so that every later part starts from a green base.

---

## The Target

By the end of this part you will have:

1. Cloned the repository and run its two npm packages (`app/` and `website/`) locally.
2. Run the numeric-core test suite and seen **all tests pass**.
3. Served the built portal and visited all its routes.
4. Understood the architecture: what each directory is, what depends on what, and why the
   whole thing deploys to GitHub Pages as static files.

If you have ever followed a tutorial where step one silently failed, you know why this part
exists. We verify the runway before the plane needs it.

## The Concept

### What you are working on

**MambaLab** is the reference application of the *Mamba in Depth* course: an interactive
explorer for selective state space models — the Mamba family. It is deliberately **tiny in
dependencies and honest in math**: the same numeric code runs in the browser (via the
bundled app), in Node (via the test suite), and in the verification checks (via plain
imports). One implementation, three execution contexts, zero drift.

The repository is a monorepo with two packages and a content pipeline:

```text
mamba-ssm-academy/
├── app/          # MambaLab: React + Vite + TypeScript app (builds to a static bundle)
│   └── src/core/ # the numeric core — plain ES modules, importable by Node AND Vite
├── website/      # the learning portal: books, tutorials, game, tracker, embedded app
│   └── public/   # content markdown + the built app bundle (website/public/app/)
├── books/        # generated .docx/.pdf deliverables (built from website/public/content)
├── training/     # slide deck, trainer guide, student guide
├── tutorials/    # this series (same files the website renders)
└── tools/        # series bible + verification checks (run-checks.sh)
```

### Why this architecture

Three decisions matter, and each one earns its keep later:

- **The numeric core is dependency-free ES modules (`app/src/core/*.js`)** — plain
  JavaScript with JSDoc types. That is unusual for a React app and completely deliberate:
  `node` can import those files directly, so the test suite (`app/tests/run-tests.mjs`) and
  the repository checks (`tools/checks/*.mjs`) exercise the *same code the browser runs*.
  No "the tests pass but the demo disagrees" class of bug.
- **The website renders the same markdown that generates the print books** —
  `website/public/content/books/main-book.md` is the source for both the online reader and
  the `.docx`/`.pdf` deliverables. One source of truth; the Draft Edition label is applied
  per output format.
- **Everything is static.** The portal, the app bundle, the downloads — all files. GitHub
  Pages serves them; there is no server to run, no database to provision, no API keys.
  Where a real Mamba deployment would have GPUs, kernels, and a serving stack, the
  embedded app runs a **client-side sandbox** — and says so in a banner, because honesty
  about what is and isn't the real thing is a course theme.

### The Four-Question Framework for this repo

:::fourq
  what="A FOSS learning ecosystem: two books, an 8-part build-it-yourself tutorial series, trainer/student guides, an interactive app, a 3D game, and a static portal — all in one GitHub repository."
  why="State space models are usually learned from papers alone; running the math yourself, with tests, closes the gap between reading an equation and trusting it."
  when="Use it for self-study (6 weeks), as a 2-day workshop, or as a reference implementation you can adapt. Do not use it as a production kernel library — the real ones (state-spaces/mamba, mamba3-jax) are linked in THIRD_PARTY_NOTICES."
  how="Read a module, run the matching lab in MambaLab or the workbook, track mastery locally, and deploy your own copy to GitHub Pages with the included workflow."
:::

## The Implementation

### Step 0.1 — Get the code

Either clone your fork or unzip the distributed archive:

```bash
git clone https://github.com/YOUR-ORG/mamba-ssm-academy.git
cd mamba-ssm-academy
```

### Step 0.2 — Install the two packages

Node.js 22 LTS (or newer) and npm 10+ are required.

```bash
cd app
npm ci          # installs exact versions from the lockfile
npm test        # runs the numeric-core suite — expect: all tests pass
cd ../website
npm ci
npm run typecheck
```

`npm ci` (not `npm install`) is deliberate: it installs exactly what the committed
`package-lock.json` pins, which is what continuous integration uses. If `npm test` fails
here, stop — later parts assume a green base.

### Step 0.3 — Run the app and the portal

```bash
# terminal 1 — MambaLab dev server (http://localhost:5173)
cd app && npm run dev

# terminal 2 — the portal (http://localhost:5174)
cd website && npm run dev
```

Six tabs live inside MambaLab (Discretization Studio, Duality Lab, Selectivity Playground,
SSD Chunk Visualizer, Mamba-3 Mechanics, Recall Arena) — one per lab in the workbook. You
will *build* all of them in Parts 1–6.

### Step 0.4 — Verify the whole system the way CI does

```bash
bash tools/run-checks.sh
```

This runs the repository checks: artifact audit, license audit, simulation smoke tests,
localStorage round-trip, keyboard/ARIA audit, embedded-app smoke test. The expected output
is a line per check ending in `PASS`. The bundle-budget check needs a build first:

```bash
cd website && npm run build
cd .. && bash tools/run-checks.sh --dist website/dist
```

## The Verification

Check each of these before moving on:

- [ ] `cd app && npm test` — every line starts with `ok`, summary says `0 failed`.
- [ ] `cd website && npm run typecheck` — exits silently (exit code 0).
- [ ] Both dev servers start; `/live-demo` shows MambaLab inside the portal.
- [ ] `bash tools/run-checks.sh --dist website/dist` — all `PASS`.
- [ ] You can name the six MambaLab tabs and the module (M2–M7) each one belongs to.

**Expected evidence (sample numbers from the reference run):** the core suite reports
20+ passing checks including `duality euler/zoh/trapezoid: scan ≡ convolution
(mad < 1e-12)` and `chunkedScan chunk=1..64 ≡ sequential`; the RecallArena replay asserts
the shipped toy models reproduce their training-time predictions exactly.

## What you learned

- The repository's shape, and the one-implementation-three-contexts trick that keeps the
  math honest.
- That "FOSS" here is not just a license file: every dependency is open source, every
  asset is generated or locally stored, and the deploy target is a static host.
- Where the honesty guardrails live: sandbox-mode banners, illustrative-data labels, and
  checks that refuse to pass on vibes.

**Common trouble:** port collisions (`--port 5175` fixes it), Node version (run
`node --version`; 22+ required), and Windows PowerShell needing `npm ci` twice when
long-path limits bite. If the checks script complains about a missing `dist`, you skipped
the build in Step 0.4 — that is the check working as intended.

*Next: Part 1 writes the first real code — the discretization rules, kernels, and scans
that everything else stands on.*
