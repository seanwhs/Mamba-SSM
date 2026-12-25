# Part 2 — The Duality Lab

> **Status: Completed — duality check < 1e-12 | Active: none | Next: Part 3 (selectivity)**

**Series:** MambaLab · **Time:** 60–75 min · **Prereqs:** Part 1

## The Target

The **Duality Lab** tab: sliders for `a`, `Δ`, and sequence length; a mode switch between
Euler / ZOH / trapezoid; one plot showing three curves sitting exactly on top of each
other (sequential scan, convolution, associative prefix scan); a live readout of the
duality error; and a browser timing table that makes the O(L) vs O(L²) trade physical.
You will also wire the plot component the other tabs reuse.

## The Concept

Seeing equality is believing it. When a learner drags the Δ slider and watches three
curves stay locked to float64 tolerance, "the convolution view is *the same model*" stops
being a sentence from a paper and becomes an observed fact. The timing table adds the
second lesson: on a real machine, the "worse" O(L²) view often *wins* below a crossover
length because it is parallel — the same argument, at GPU scale, is why SSD schedules
training as matmuls while inference stays sequential. Complexity and wall-clock are
different claims; measurements belong to different columns.

## The Implementation

### Step 2.1 — the plot component (`app/src/components/ui.tsx`)

A canvas line plot, DPR-aware, with axes, gridlines, dashed-series support, and an
optional marker layer. It takes `series: {points, color, label, dash?}[]`. The tab code
re-renders it whenever memoized computation changes. (Ship the version in this repo; the
exercise is reading it until the `useEffect` draw routine feels obvious.)

### Step 2.2 — the tab (`app/src/tabs/DualityLab.tsx`)

State: `{mode, a, dt, len}` → memoized `params` → three memoized computations:

```tsx
const scan = useMemo(() => scanSequential(params, xs), [params, xs])
const duality = useMemo(() => checkDuality(params, xs), [params, xs])
const prefix = useMemo(
  () => associativePrefixScan(Array(len).fill(Math.exp(a * dt)), xs),
  [a, dt, len, xs],
)
```

`checkDuality` may throw for time-varying params — we wrap it and render a friendly
message instead of a red screen. The timing table uses `timeFn` from `core/bench.js`
(warmup runs, median of samples) so the numbers are honest *enough* to teach with, and
labeled "Measured in your browser (illustrative)".

### Step 2.3 — wire the tab into the shell

`App.tsx` maps tab ids to components; add yours to the `TABS` array with an
`aria-selected`-managed `role="tab"`. Accessibility is part of the definition of done in
this series: every control has a label, every plot an `aria-label`, every interactive
element a visible focus ring (the repository checks grep for this — see Part 7).

## The Verification

- Drag Δ from 0.05 to 1.0 across all three modes: the error readout never leaves
  `x.xxe-13 … x.xxe-16` territory.
- Set L to 32, then 1024: the convolution timing grows quadratically (roughly ×1000),
  the scan roughly ×32, the prefix scan least of all — directionally, on your machine,
  with your numbers printed below the plot.
- `npm test` still green.

:::lab{id="m3-trap-2" title="The Selective-Kernel Trap"}
**Named trap:** asking "what is the kernel of the selective model?" — then averaging
per-token kernels into one.

**Reproduce:** try to call `scanAsConvolution` with an array `dt` — the function throws
by design. Now *imagine* averaging the per-step α's into a mean kernel (a real mistake we
have seen in code review): the state trajectory diverges by tens of percent on mixed
store/ignore streams.

**Corrective derivation:** with per-step α_t, the weight of token s in state t is the
*path product* `Π_{r=s+1..t} α_r` — a product of different terms per (s,t) pair. A single
kernel k_{t−s} cannot represent a family of path products; no averaging recovers it
because the map (α sequence) → (kernel) is not linear.

**Self-check:** which Part 3 control *demonstrates* the averaging error visually? (The
ablation slider — collapsing all Δ_t to one value is exactly the bad average.)
:::

## What you learned

UI discipline around honest computation: memoization boundaries that mirror the math's
invariants, errors surfaced as messages (never silent), timings labeled illustrative.

*Next: Part 3 breaks time-invariance on purpose — and shows why that break is Mamba's
superpower.*
