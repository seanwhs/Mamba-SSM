# Part 1 — The Numeric Core

> **Status: Completed — tests green | Active: none | Next: Part 2 (the Duality Lab UI)**

**Series:** MambaLab — building the interactive SSM explorer
**Time:** 90–120 minutes · **Prereqs:** Part 0 (`badge: node-basic`, `badge: linear-algebra` recommended)
**You will build:** `app/src/core/discretize.js`, `app/src/core/scan.js`, `app/src/core/linalg.js` — and the test suite that keeps them honest.

---

## The Target

One folder of plain ES modules that answers three questions in code:

1. How does a continuous equation `h'(t) = a·h(t) + b·x(t)` become a discrete recurrence —
   under three different discretization rules (Euler, ZOH, trapezoid)?
2. Where do the recurrence view and the convolution view agree *exactly*, and how do we
   prove it (to float64!) inside a test?
3. How does the chunked SSD algorithm — the workhorse of Mamba-2/Mamba-3 training —
   produce chunk-size-invariant results?

Everything later (UI tabs, parity demos, the trained toys) calls these functions. If this
part is right, the rest of the series is mostly presentation.

## The Concept

### From one equation to three recurrences

The continuous SSM reads `h'(t) = a·h(t) + b·x(t)` with output `y = c·h`. To run it on
tokens we integrate across each step of size Δ. The three rules in `discretize.js`:

| Rule | Recurrence | Character |
|---|---|---|
| Exponential-Euler | `h_t = α·h_{t−1} + Δ·b·x_t`, α = e^{aΔ} | What Mamba-1/2 use; first-order error O(Δ²) locally |
| Zero-Order Hold | `h_t = α·h_{t−1} + ((e^{aΔ}−1)/a)·b·x_t` | Exact when the input is constant over the step |
| Exponential-Trapezoidal | `h_t = α·h + β·(bx)_{t−1} + γ·(bx)_t`, β=(1−λ)Δα, γ=λΔ | Mamba-3; second-order as λ→½; blends two writes |

Two subtleties worth pausing on:

- **`expm1` is not pedantry.** `(e^{aΔ} − 1)/a` explodes for tiny `a·Δ` in floating point;
  `Math.expm1(a*dt)/a` keeps ZOH numerically sane. The same care appears in the NumPy
  trainer later (`logaddexp` for softplus).
- **The trapezoid's `bx_prev` is a state extension.** Blending the previous write means the
  inference cache must carry `bx_prev` alongside `h` — you can see exactly this field in
  the community Mamba-3 implementations' cache layouts. Small equation, systems
  consequence.

### The two views and their exact agreement

Unroll the LTI recurrence and you get `y_t = Σ_{s≤t} k_{t−s}·x_s` — a convolution with
kernel `k_j` (the impulse response, `ltiKernel`). The recurrence computes that sum in
O(L) steps; the convolution does O(L²) work but each output is independent — parallel.
`checkDuality` runs both and reports the mean absolute difference. Our test asserts it is
below `1e-12`. That number is the whole duality claim in one line.

**The boundary:** the kernel only exists when a, b, c, Δ are *constants*. The moment Δ
depends on the token (Part 3's selectivity), the convolution view throws — and we make it
throw, with an explanatory error, because "which view survives selectivity" is the exact
knowledge M4 examines.

### Chunked SSD and invariance

For scalar-times-identity recurrences (`h_t = α_t·h_{t−1} + w_t`), the unrolled solution
is `h_t = (Π_{r≤t} α_r)·h_0 + Σ_{s≤t} (Π_{s<r≤t} α_r)·w_s`. The double product is a
lower-triangular matrix of decay products — a **semiseparable matrix**, the same shape as
a causal attention mask. The chunked algorithm (`chunkedScan`): cut the sequence into
chunks, compute intra-chunk contributions with one masked matrix pass (we use log-space
prefix products for stability), pass only the chunk-end state to the next chunk. The math
is identical for any chunk size — which is exactly what the test asserts for chunk sizes
1, 3, 4, 7, 16, 64. Invariance is not a hope; it is an assertion.

:::keyconcept
  title="Prefix sums make recurrences parallel"
The combine `(α₂, w₂) ∘ (α₁, w₁) = (α₂α₁, α₂w₁ + w₂)` is associative. Any associative
operation has an O(log L) parallel prefix algorithm. That single algebraic fact is why a
sequential recurrence can be scheduled as parallel GPU work — first via scans, then via
SSD's matmul formulation. `associativePrefixScan` implements the classic up/down-sweep.
:::

## The Implementation

Work in `app/src/core/`. Create each file exactly as shown (the repository ships the
finished versions — typing them yourself at least once is the point of the exercise).

### Step 1.1 — `linalg.js`, the ten-line toolbox

`dot`, `matVec`, `matMul`, `outer`, `hadamard`, `rmsNorm`, `softplus`, `sigmoid`,
`cumprod`, `meanAbsDiff`. Two details the tests will hold you to:

```js
export function softplus(x) {
  if (x > 30) return x                    // avoid exp overflow
  return Math.log1p(Math.exp(x))
}

export function rmsNorm(v, eps = 1e-5, gamma = 1) {
  let acc = 0
  for (const x of v) acc += x * x
  const inv = gamma / Math.sqrt(acc / v.length + eps)
  return v.map((x) => x * inv)
}
```

`rmsNorm` is here because Mamba-3's BCNorm normalizes the B and C projections with
exactly this op — when Part 5 needs it, it is already tested.

### Step 1.2 — `discretize.js`

Three exports carry the module: `stepScalar` (one step, any rule), `ltiKernel`
(impulse response for the LTI case), `convolve` (naive but parallel-friendly). The
trapezoid branch is the interesting one:

```js
case 'trapezoid': {
  const beta = (1 - lambda) * dt * alpha
  const gamma = lambda * dt
  return alpha * h + beta * bxPrev + gamma * bxCurrent
}
```

Note the kernel for the trapezoid rule has a special first lag (`k_s = α^{s−1}(γα + β)`
for s ≥ 1) — the two-band structure the Mamba-3 paper describes when it composes its
lower-triangular decay mask with a "two-band" trapezoid matrix.

### Step 1.3 — `scan.js`

`scanSequential` (the O(L) loop, mode-generic), `scanAsConvolution` (throws on
time-varying params — do not swallow that), `checkDuality`, `chunkedScan`,
`sequentialScanVec` (the reference), and `associativePrefixScan`.

The chunked scan works in log space:

```js
const logPrefix = …                 // prefix sums of log(alpha), clamped ≥ 1e-300
const decay = Math.exp(logPrefix[ti] - logPrefix[si])   // α^{ti−si} within chunk
```

Multiplying thousands of small α's underflows float64; differences of log prefix sums do
not. This is the same trick production SSD kernels use.

### Step 1.4 — the test suite

`app/tests/run-tests.mjs` imports the core **directly from Node** (no bundler — the
modules are plain ESM) and asserts the invariants:

- ZOH total kernel weight equals the exact DC gain `(1 − e^{aΔT})/−a`;
- duality `meanAbsDiff < 1e-12` for all three modes;
- time-varying parameters throw in the convolution view;
- `chunkedScan` ≡ `sequentialScanVec` for chunk sizes 1, 3, 4, 7, 16, 64 (state AND outputs);
- prefix scan ≡ sequential (scalar), `rotaryTrickScan` ≡ `complexPairScan` (Part 5's file,
  tested here too), plus linalg and bench sanity checks.

Run `npm test`. Every line should read `ok`.

## The Verification

:::lab{id="m3-trap-1" title="The Truncated Kernel Trap"}
**Named trap:** truncating the impulse response "because it decays anyway."

**Reproduce:** in the Duality Lab (next part), set a = −0.05 (slow decay) and compare
`checkDuality` on L = 64 against a kernel truncated at 32 lags. The scan is exact; the
truncated convolution is wrong by exactly the mass of the discarded tail — visible drift
on slowly-decaying channels.

**Corrective derivation:** the SSM's output is `Σ_{s≤t} k_{t−s}·x_s` over ALL s ≤ t.
Truncation replaces the true kernel with k·1[j < T]; the error term is
`Σ_{s<t−T} k_{t−s}·x_s`, bounded by `max|x|·Σ_{j≥T} k_j`. For α = e^{−0.05·0.1} ≈ 0.995,
the tail mass after 32 lags is still ≈ 15% — the truncation error is not small, it is a
different model.

**Self-check:** why does the scan view not have this problem? (Answer at the bottom of
this part.)
:::

Run, and match, this evidence:

```text
$ cd app && npm test
  ok  duality euler: scan ≡ convolution
  ok  duality zoh: scan ≡ convolution
  ok  duality trapezoid: scan ≡ convolution
  ok  chunkedScan chunk=1 ≡ sequential
  …
  24 passed, 0 failed
```

(Exact count grows as parts add files — never a single FAIL.)

## What you learned

- Three discretizations, their exact recurrences, and their error characters — the base
  vocabulary for every later module.
- Why duality is *exact* rather than approximate, and what breaks it (selectivity).
- Log-space prefix products, and why the chunked SSD algorithm is invariant to chunk size.
- A test suite that runs the same code the browser will — the habit that keeps the whole
  project honest.

**Self-check answer:** the scan never materializes the kernel — it applies the recurrence
step-by-step, so there is nothing to truncate. Truncation is a disease of the
convolution *representation*, not of the model.

*Next: Part 2 gives these functions a face — sliders, plots, and the timing experiment
that makes the training-vs-inference story physical.*
