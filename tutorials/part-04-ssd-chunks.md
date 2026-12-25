# Part 4 — SSD Chunk Visualizer

> **Status: Completed — invariance asserted | Active: none | Next: Part 5 (Mamba-3 mechanics)**

**Series:** MambaLab · **Time:** 60–75 min · **Prereqs:** Part 1, Part 2

## The Target

The **SSD Chunk Visualizer** tab: sliders for chunk size, per-step decay, and sequence
length; a live grid showing *who computes what* (the semiseparable mask: intra-chunk
causal band bright, same-chunk future dim, cross-chunk dark); a work-accounting readout
("work in matmuls ≈ X%"); and the chunked-vs-sequential output plot with the invariance
error printed.

## The Concept

Mamba-2's SSD insight is two moves in one:

1. **Restrict A to scalar-times-identity** so every state channel shares one decay
   α_t. Unrolling, Y = M∘W where M[t][s] = Π_{r=s+1..t} α_r is *lower-triangular and
   low-rank-correctable* — a **semiseparable matrix**. That is literally the causal mask
   shape of attention, which is why the paper's title says "Transformers are SSMs."
2. **Chunk the sequence** so M becomes block-lower-triangular: the diagonal blocks are
   intra-chunk matmuls (tensor-core food); the strict blocks reduce to passing chunk-end
   states sequentially (O(L/C) handoffs).

The training/inference asymmetry this produces is worth memorizing: *training* loves the
matmul view (parallel, tensor cores); *decode* stays sequential with a fixed-size state.
Chunk size is a pure performance knob — the outputs cannot move, which the test suite
asserts to 1e-12 across chunk sizes 1–64.

## The Implementation

### Step 4.1 — grid rendering

The mask is `(L × L)` cells; cell brightness: `c ≤ r && sameChunk → 1` (computed),
`sameChunk → 0.25` (masked future inside chunk), else `0` (handled by handoff). With
L up to 96 that is 9216 divs — cheap. The grid re-renders when chunk size or L changes;
wrap it in `overflow-x: auto` so phones scroll instead of shattering the layout.

### Step 4.2 — work accounting

`intra = nChunks · C² · N` vs `inter = (nChunks − 1)·N`; the readout shows the matmul
fraction. Slide C from 2 to 24 and watch the fraction climb — then recall the flip side:
bigger C also grows activation memory by C×. The tab intentionally shows the compute
side only and *says so*; the memory side is Workbook L4's exercise.

### Step 4.3 — reuse, don't fork

The chunked math is Part 1's `chunkedScan`; the tab only visualizes. If you ever find
yourself re-implementing the recurrence inside a React component in this series — stop;
the core exists so the UI stays thin and the tests stay meaningful.

## The Verification

- Chunk-size sweep 2 → 24: the invariance error stays ≤ 1e-12 and the output plot does
  not twitch.
- The mask's bright band width tracks C, the number of bands tracks ⌈L/C⌉.
- `npm test` — chunk invariance still green.

:::lab{id="m5-trap-1" title="The Shape-Swap Trap"}
**Named trap:** transposing the write matrix between the intra-chunk and cross-chunk
paths (a genuine bug class in chunked kernels — the community JAX Mamba-3 implementation
guards it with golden parity tests for exactly this reason).

**Reproduce (worksheet L4):** on paper, write the einsum for intra-chunk
`Y[t,s] = C_t·(Π α)·B_s·x_s` with shapes (C×D)(D)(D)(P) — then "simplify" by flipping
one index. The unit test `chunkedScan ≡ sequential` catches it immediately; without the
test, the error hides as a subtle quality regression.

**Corrective derivation:** the cross-chunk path carries `h_chunkend[p]` per channel p —
a (P,)-vector per chunk — while intra-chunk terms mix the D axis. Mixing the two D/P
roles silently broadcasts instead of multiplying. State the einsum for every term with
all indices named; any term you cannot name is a bug you have not found yet.

**Self-check:** why do we clamp log α at 1e-300? (α exactly 0 would be −∞ in log space;
the clamp keeps the prefix-sum finite under degenerate inputs.)
:::

## What you learned

The SSD equivalence as a *shape* statement you can draw; chunk size as pure performance;
and why golden/sequential references are the safety net for chunked (or any blocked)
numeric code.

*Next: Part 5 adds Mamba-3's three pillars — a trapezoid gate you can slide, a phase
wheel you can spin, and arithmetic intensity you can measure.*
