# Part 7 — Embedding & Deploying

> **Status: Completed — workflow green | Active: none | Next: the workbook labs**

**Series:** MambaLab · **Time:** 90 min · **Prereqs:** Parts 0–6, a GitHub account

## The Target

1. The portal's **/live-demo** route: MambaLab embedded in a sandboxed iframe with
   Reset / View Source / Open Tutorial Step / Full-screen controls and the
   *client-side sandbox* banner.
2. The build pipeline: `app` (base `./`) → `website/public/app/` → website bundle →
   GitHub Pages via `.github/workflows/deploy-pages.yml`.
3. The verification gates: `tools/run-checks.sh` — license audit, artifact audit, bundle
   budget, offline-fallback scan, localStorage round-trip, keyboard/ARIA audit, embedded
   app smoke test, and the Part-1 simulation suite.

## The Concept

**Why an iframe?** Two reasons, one technical, one pedagogical. Technically: the embedded
app stays an *independent artifact* — same bundle as standalone, same relative-asset
base (`base: "./"`), zero coupling to the portal's router or styles, and a hard
permission boundary (`sandbox="allow-scripts allow-same-origin allow-pointer-lock"`).
Pedagogically: the frame *is* the lesson — a real deployment boundary, with a banner
admitting it is a client-side sandbox (no GPU kernels here), and a Reset button that
resets a real piece of state.

**Why `VITE_BASE`?** GitHub Pages serves user sites at `https://user.github.io/repo/`.
Every asset URL must carry `/repo/`. The rule set, exactly:

- `website/vite.config.ts`: `const base = process.env.VITE_BASE ?? "/";`
- `main.tsx`: `<BrowserRouter basename={import.meta.env.BASE_URL}>`
- No hard-coded `/assets/...` anywhere — Vite rewrites from `base`.
- `postbuild.mjs` copies `dist/index.html → dist/404.html` so deep links survive
  refreshes, and drops `.nojekyll` so Pages serves the tree verbatim.
- CI sets `VITE_BASE: /${{ github.event.repository.name }}/` — the workflow works
  unchanged in any fork.

**Why checks in CI?** Because a static site's failure modes are silent: a wrong base path,
a CDN reference that breaks offline, an unstyled button nobody keyboard-navigated. The
checks encode the guarantees as scripts with pass conditions — and they run both locally
(`bash tools/run-checks.sh --dist website/dist`) and in the deploy workflow, so a push
that breaks a guarantee *cannot* deploy.

## The Implementation

### Step 7.1 — the embed route (`website/src/pages/LiveDemo.tsx`)

The iframe points at `${import.meta.env.BASE_URL}app/index.html`. Reset works two ways,
on purpose: the parent clears the app's localStorage keys (same origin, so allowed), and
posts `{type: 'ssm-academy:reset'}` which the app's own listener also handles (useful if
storage is blocked). Full-screen uses the Fullscreen API on the wrapper div. Update the
**View Source** link to point at your fork's `app/` directory — the shipped URL is a
placeholder you are meant to replace with your repository URL.

### Step 7.2 — the deploy workflow

Read `.github/workflows/deploy-pages.yml` top to bottom: Node 22 with npm caching keyed
on both lockfiles; **app builds first** and copies its `dist/` into
`website/public/app/`; website builds with `VITE_BASE`; checks run against the built
output; the Pages artifact uploads and deploys. Enable it: repository **Settings → Pages
→ Build and deployment → Source: GitHub Actions**.

### Step 7.3 — local rehearsal of Pages conditions

```bash
cd website
VITE_BASE=/mamba-ssm-academy/ npm run build
npx serve dist -s          # then visit http://localhost:3000/mamba-ssm-academy/
```

Click through every route, hard-refresh on a deep link (the 404.html copy handles it),
and open /live-demo. Anything that 404s or shows unstyled is a base-path leak — find it
by searching the built HTML/JS for a literal `/assets/`.

## The Verification

- `bash tools/run-checks.sh --dist website/dist` — every check `PASS`, including:
  - *artifact audit*: books, deck, guides, tutorials, app bundle all present and non-empty;
  - *bundle budget*: main ≤ 400 KB gzip, game chunk ≤ 1 MB gzip, app bundle ≤ 300 KB gzip;
  - *offline fallback*: no external `http(s)` fetches in the built app bundle;
  - *localStorage round-trip*: export → wipe → import → deep-equal (the real functions);
  - *keyboard/ARIA audit*: interactive elements labeled, focus-visible present;
  - *embedded app smoke*: `app/index.html` exists, mount div present, core symbols in the bundle;
  - *simulation smoke*: the Part-1 invariants re-run from the shipped sources.
- Push to GitHub; Actions goes green; the site serves at `https://<user>.github.io/<repo>/`.
- In the deployed site: navigate directly to `/tutorials/part-01-core-math` and refresh —
  no 404. Open /live-demo and press Reset — the Arena reloads clean.

:::lab{id="m8-trap-1" title="The Works-Locally Trap"}
**Named trap:** the demo that works at `localhost:5173` and dies at
`user.github.io/repo/` — the classic absolute-path leak.

**Reproduce:** set `base: '/'` (ignore `VITE_BASE`), deploy, then hard-refresh a deep
link: white screen, `GET /assets/index.js → 404`.

**Corrective derivation:** under base `/repo/`, the document URL is
`/repo/tutorials/part-01`; a literal `/assets/…` resolves against the origin root —
outside the deployment. Relative resolution (`base` set, Vite rewriting, basename on the
router, 404.html fallback) makes every URL a function of the deployment prefix.

**Self-check:** why does the app bundle use `base: './'` instead of `VITE_BASE`? (It is
served from *two* prefixes — `/app/` standalone and inside the site — so it must be
prefix-agnostic relative to its own index.html.)
:::

## What you learned

Deployment as a set of checkable guarantees rather than a hope; sandboxing and reset as
first-class UX; and the discipline of rehearsing the production prefix locally before
pushing.

**The series is complete.** MambaLab is built, tested, embedded, and deployed. From here:
run the workbook labs against your deployment, track mastery on /progress, and when you
are ready for the real kernels, follow THIRD_PARTY_NOTICES.md into the upstream
repositories — you now read their code as someone who has built the ideas from scratch.
