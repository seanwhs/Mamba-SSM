# Part 3 — The Selectivity Playground

> **Status: Completed — ablation slider works | Active: none | Next: Part 4 (SSD chunks)**

**Series:** MambaLab · **Time:** 60–75 min · **Prereqs:** Part 1 (`badge: linear-algebra`)

## The Target

The **Selectivity Playground** tab: pick one of three toy sentences; watch per-token Δ_t
computed from a transparent class policy (digits store, punctuation ignores, letters
neutral); a state trajectory plot; and — the star — an **ablation slider** that linearly
collapses selectivity to "one Δ fits all", making the cost of *not* being selective
visible as smearing memory.

## The Concept

Mamba's headline move (the S6 layer) is to make Δ, B, C functions of the token. The
mechanism is three small projections plus two stabilizers that this tab makes visible:

- Δ comes from a softplus of a projection, then clamps into `[dt_min, dt_max]` — exactly
  the parameterization production code uses (Mamba's `dt_bias` init is log-uniform in
  that range). The softplus keeps Δ positive; the clamp keeps it sane.
- The per-step decay is `α_t = e^{a·Δ_t}`: large Δ ⇒ strong write AND fast forgetting.
  This *tension* is the whole story: a token cannot both persist and flush. Selectivity
  is the policy that resolves it per token.

The class table here is hand-set — a "glass-box S6". Production models learn the table;
the geometry (write/forget trade per unit Δ) is identical.

## The Implementation

### Step 3.1 — `app/src/core/selective.js`

`classifyToken` (regex classes), `DEFAULT_DT_TABLE = {store: 0.4, neutral: 1.2, ignore: 4.0}`
(continuous-rate scale), `buildSelectiveParams` producing per-step `{dts, alphas, classes,
writes, gate}` with the ablation mix

```js
const r = table[cls] * (1 - ablate) + meanRate * ablate
```

and `memoryProfile` — effective memory and half-life from suffix products of α. The
ablation slider feeds `ablate`; at 1.0 all tokens share the mean rate (the test suite
asserts `Set(dts).size === 1`).

### Step 3.2 — the tab

The trajectory plot runs the *real* `scanSequential` from Part 1 with per-step `dt` and
`b` arrays — no parallel math. The chips row renders the token classes; the plot's marker
layer colors each Δ by class. Note what the tab does NOT do: it does not pretend to be a
trained model. The panel copy says "the policy is a transparent table" — the honesty
rule again.

## The Verification

- With full selectivity, digit chips sit at Δ ≈ 0.4 (persisting), punctuation at ≈ 4.0
  (flashed over); the state plot shows digits accumulating while punctuation barely
  moves the line.
- Slide ablation to 100%: every chip shows the same Δ; the trajectory smears — punctuation
  bumps now permanently dent the state.
- `npm test`: the ablation and half-life assertions pass.

:::lab{id="m4-trap-1" title="The Bigger-Δ-is-Better Trap"}
**Named trap:** tuning Δ up everywhere "to learn faster."

**Reproduce:** in the studio, set the store class rate to 4.0 (same as ignore). Digits
now write strongly — and decay at α ≈ e^{−4} per step, gone in two tokens. The state
plot flatlines after each digit: memory amnesia.

**Corrective derivation:** the retained weight of a digit written at step s, read at T,
is `Δ_s·Π_{r=s+1..T} α_r = Δ_s·e^{a·Σ_{r>s}Δ_r}`. Raising every Δ raises the write
*and* the exponent — for any horizon longer than ~1/Δ, the decay wins. The optimum Δ
for a memory channel scales like 1/(read-horizon), not "as large as possible."

**Self-check:** Mamba initializes dt_bias log-uniformly in [0.001, 0.1] — why the *small*
upper bound? (Production horizons are thousands of tokens; the init seeds long-memory
channels.)
:::

## What you learned

Selectivity as policy, not magic; the write/forget tension that makes Δ a real
hyperparameter; and the habit of reading a model's initialization ranges as *design
intent* about memory horizons.

*Next: Part 4 — how training makes this parallel anyway: the chunked SSD mask, drawn
live.*
