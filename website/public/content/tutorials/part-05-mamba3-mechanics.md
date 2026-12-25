# Part 5 — Mamba-3 Mechanics

> **Status: Completed — equivalence asserted | Active: none | Next: Part 6 (training the toy models)**

**Series:** MambaLab · **Time:** 90 min · **Prereqs:** Parts 1–4 (`badge: linear-algebra`)

## The Target

The **Mamba-3 Mechanics** tab: pillar-by-pillar interactive demonstrations —

1. **Exponential-trapezoidal discretization:** a λ slider over the kernel and a global
   error comparison of Euler vs trapezoid on `y′ = −y`;
2. **Complex state via the RoPE trick:** a phase-step slider; the rotating state's
   magnitude and cos-component plotted over a bit sequence; the two implementations
   (`complexPairScan` and `rotaryTrickScan`) shown equivalent to float64;
3. **MIMO arithmetic intensity:** rank R and state-size sliders over a MAC-counting model
   (`decodeFlops`) plus a browser micro-timing, with the paper-reported context stated as
   the paper's claims.

## The Concept

Mamba-3 (Lahoti et al., arXiv:2603.15569 — ICLR 2026; CMU/Princeton/Together AI) rebuilds
the selective SSM around an *inference-first* philosophy. Its three pillars, and why each
is interesting enough to earn a tab:

- **Trapezoidal discretization** — Euler weights only the current write; the trapezoid
  blends the previous and current writes through a learned gate λ_t, restoring second-order
  accuracy. Because the write now straddles two tokens, the state transition itself does
  local mixing: **the standalone `conv1d` of Mamba-1/2 disappears** — one fewer kernel
  launch, no conv-state in the inference cache. Crucially for training, the SSD story
  survives: the decay mask just composes with a two-band trapezoid matrix.
- **Complex state via RoPE** — a real, monotone state can only scale; it cannot rotate,
  so it cannot track parity or modular arithmetic. Give the state phase — h_t =
  α·R(θ_t)·h_{t-1} + w — and cos(Θ) tracks cycles. The trick: you never need complex GPU
  kernels. Absorb the cumulative rotation into B and C (rotate B_s by −Θ_s, C_t by −Θ_t)
  and run a plain real scan — algebraically identical, which `rope.js` proves numerically
  and the test suite asserts to 1e-10.
- **MIMO rank-R writes** — decode is memory-bandwidth bound: the state tensor moves
  through HBM every token and the GPU's compute units idle. Rank-R writes do R× the math
  on the *same bytes*: the outer product b⊗x becomes a (D×R)·(R×P) product, R = 4 by
  default. The paper reports this turns idle FLOPs into accuracy — quality matching
  Mamba-2 at half the state size (their numbers, cited as theirs).

Plus **BCNorm** — RMS normalization of B and C (the QK-Norm analogue) with learnable
biases — which stabilizes training now that A too is data-dependent. All of it composes
into the block diagram the tab prints: fused in-projection → BCNorm → cumulative angle →
trapezoid scan → SiLU-gated output.

## The Implementation

### Step 5.1 — `app/src/core/rope.js`

`complexPairScan` (true 2×2 rotation per pair), `rotaryTrickScan` (rotate writes/reads by
the cumulative angle, plain scan), `parityPhases` (bit 1 → half-turn), `polarTrace`. The
equivalence derivation lives in the file's docstring — the reversal trick
`Re(conj(c)·e^{iΘ}ĝ) = Re(conj(e^{−iΘ}c)·ĝ)` in two lines of algebra.

### Step 5.2 — `app/src/core/bench.js`

`decodeFlops(dState, rank, heads)` — SISO ≈ 4·N MACs/token/layer, MIMO ×R — and `timeFn`.
Small, honest, labeled.

### Step 5.3 — the tab

Three panels, one per pillar; the composition diagram in a `<pre>`; pills that assert
"no conv1d", "constant decode state", and warn about the extended cache (state + Bx_prev
+ running angle — three things Mamba-2 never carried; the community JAX implementation's
`Mamba3Cache` names exactly these).

## The Verification

- The two rotation implementations agree ≤ 1e-10 on the readout — the tab prints the max
  diff, the test asserts it.
- Set λ = 1: the trapezoid kernel collapses onto the Euler kernel (γ = Δ, β = 0) — the
  slider's extremes are sanity anchors.
- Parity demo: with phase steps of π per bit-1, the readout's cos-component flips sign on
  every 1-bit — set the slider to π and verify the sign flips match the bits.
- `npm test` — the rope and bench sections green.

:::lab{id="m6-trap-1" title="The Cache-Amnesia Trap"}
**Named trap:** deploying Mamba-3 decode with a Mamba-2-shaped cache (state only).

**Reproduce (worksheet):** run the sequential recurrence with and without `bx_prev`
carried across steps at λ = 0.7 on a pulse train — outputs diverge within two tokens.

**Corrective derivation:** at step t the trapezoid needs `(bx)_{t−1}` — the previous
*write*, which no longer exists in any "current state" you can recompute from h alone.
The recurrence is second-order in the writes; its state space is (h, bx_prev, Θ).
Every production cache you will read (state-spaces/mamba Mamba-3, mamba3-jax) carries all
three — plus the running angle, because Θ is part of the *state* now.

**Self-check:** why does dropping conv1d shrink the cache further? (No conv state — the
window that conv1d carried is now inside bx_prev.)
:::

## What you learned

The three pillars as small, testable deltas over Mamba-2 — a discretizer upgrade, a state
extension with a rotation, and an arithmetic-intensity play — and the systems
consequences (cache contents, kernel count) that follow from each.

*Next: Part 6 — we stop hand-designing policies and train two tiny models: gradient
checks, accuracy curves, and exported weights the app will replay.*
