# MambaLab

The interactive reference application of **Mamba in Depth** — six hands-on tabs for
selective state space models. React 19 + Vite 7 + TypeScript; the numeric core
(`src/core/*.js`) is dependency-free ES modules importable by Node *and* the browser,
so the tests and the UI run the same code.

## Commands

```bash
npm ci          # exact lockfile install
npm test        # numeric-core suite (duality, chunk invariance, RoPE trick, model replay)
npm run dev     # dev server
npm run build   # static bundle (base "./" — works on any subpath)
```

## Tabs

Discretization Studio (M2) · Duality Lab (M3) · Selectivity Playground (M4) ·
SSD Chunk Visualizer (M5) · Mamba-3 Mechanics (M6) · Recall Arena (M6/M7 — replays
the four toy models trained by `tools/train_recall.py`).

## Trained toy weights

`public/weights/*.json` are produced by the NumPy trainer:

```bash
cd tools && python3 train_recall.py            # all four models
python3 train_recall.py only parity-rotary     # retrain one
```

Gradient checks (central finite differences) run before training and abort on
mismatch. Results are illustrative modeling on synthetic data (seed 7, P=8, D=8) —
see `tools/training-report.md`. The shipped application has no Python dependency.

## Embedding

`npm run build` emits a static bundle with relative asset paths; the portal copies
`dist/` into `website/public/app/` and embeds it in a sandboxed iframe at
`/live-demo` (reset via postMessage `ssm-academy:reset`).
