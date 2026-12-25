# Part 6 — Training the Toy Models

> **Status: Completed — gradient checks pass | Active: none | Next: Part 7 (embed & deploy)**

**Series:** MambaLab · **Time:** 2–3 h (mostly unattended training) · **Prereqs:** Part 5, `badge: py-basic`

## The Target

`app/tools/train_recall.py` — a NumPy-only trainer that produces the four JSON weight
files the Recall Arena replays:

| Model | Task | Flavor | Reference result (seed 7) |
|---|---|---|---|
| recall-euler | associative recall | Mamba-2-style monotone state | eval ≈ **1.00** |
| recall-rotary | associative recall | trapezoid + phase rotation | eval ≈ **1.00** |
| parity-euler | parity (XOR of 8 bits) | Mamba-2-style monotone state | eval ≈ **0.50** (chance) |
| parity-rotary | parity | trapezoid + phase rotation | see the report |

Plus `app/tools/training-report.md` — regenerated from the JSONs on every run, with the
accuracy curves the Arena plots. **These are illustrative toy-scale results** (P = 8,
D = 8, one layer), produced on CPU in minutes; they demonstrate mechanisms, they are not
benchmarks of any real model.

## The Concept

### Why associative recall needs an outer-product state

Our first design attempt (a per-channel diagonal write, b ⊙ x) plateaued at ≈ 46% on
3-pair recall: with elementwise writes the memory cannot *bind* a key to its value —
reads interfere, and the best it learns is value-frequency statistics. That failure is
instructive and worth reproducing (Workbook L5 asks you to). The fix is the real SSM
shape: state **H** is a (P × D) matrix and the write is an outer product
`H += Δ·outer(x, b)`. A read `y_p = c·H[p,:]` then computes Σ_s (c·b_s)·x_s[p] — the
score c·b_s *is* a linear-attention score. The state is a key-value memory; that is the
SSD bridge in one line of code.

### Why binding needs a width-2 window

With pairs `[K, V]`, the value's write must know its key. But b_s is computed *from* the
value token — a content-matched score is impossible in one layer without cross-token
mixing. Real Mamba-1/2 use a causal conv1d; Mamba-3 drops the conv but keeps a width-2
window via the trapezoid's previous-write blend. Our trainer mirrors this with an
explicit width-2 input mix `mix_t = x_t + ρ·x_{t−1}` (learnable ρ) — the same role,
made visible. On this task, ρ is what lets the queried key's embedding ride along into
the value's write.

### Why parity separates the flavors

Parity of 8 bits: the logits are linear in the final state, and with a monotone real
decay the state is a linear functional of per-token features — parity (XOR, a product of
±1 features) is **not linearly expressible**. Training pins the euler flavor at exactly
chance (loss ≈ ln 2 = 0.693): not slow, *impossible*. The rotary flavor carries the
running phase Θ = Σθ_s; cos(Θ) is the running parity. To escape the flat saddle at
θ ≈ 0 (where parity is invisible and gradients vanish — a real failure mode we verified
with a small phase init), the trainer initializes the angle projection with a
task-dependent phase scale (see `PHASE_SCALE` in the script and the note in Module M7).

### The gradient checker is the product

Hand-written reverse-mode backprop is where solo projects die. Ours is guarded by a
**central finite-difference check** on random parameter coordinates that runs *before*
training and aborts on mismatch (`worst rel err > 1e-4`). The shipped run reports
`3.0e-08 (euler)` and `1.7e-07 (rotary)`. If you extend the model, extend the check —
it has already caught three real bugs during this project's development (a batch-mean
scaling slip, a crossed phase-derivative pairing, and a trapezoid pending-gradient
double-scaling). Trust the checker, not your derivation confidence.

## The Implementation

### Step 6.1 — the task generators

`gen_recall_episode`: 3 distinct keys, random values, query one pair — tokens end with
`QUERY, K_q` (the readout happens at the query key's own step, so the read query c is
content-dependent). `gen_parity_episode`: 8 bits + `?`. Both seeded (`default_rng(7)`)
and embedded as JSON samples **with the NumPy model's own predictions** so the JS replay
can assert bit-level parity of the two forward implementations.

### Step 6.2 — the forward (mirror it in JS later)

```python
mix  = x_t + rho * x_prev            # width-2 local mix
dt   = softplus(<x_t, wDt> + bDt)    # scalar step
b    = WB @ mix                      # write key   (D,)
c    = WC @ x_t                      # read query  (D,)
alpha = exp(-exp(ALog) * dt)         # per-content-channel decay
euler :  H = diag(alpha) @ H + dt * outer(x_t, b)
rotary:  theta_cum += <x_t, wAng> * dt
         b ← rotate_pairs(b, theta_cum); c ← rotate_pairs(c, theta_cum)
         write = dt * ((1-λ/2)·outer(x_t, b) + (λ/2)·outer(x_prev, b_prev))
         H = diag(alpha) @ H + write        # λ = sigmoid(<x_t, wTrap> + bTrap)
readout: y = H @ c_T + Dskip * x_T ; logits = WOut @ y + bOut
```

### Step 6.3 — training loop and export

Adam, batch 64, lr 3e-3 (5e-3 for parity-rotary), accuracy evaluated every 250 steps on
held-out episodes; curves land in the JSON `meta.accuracyCurve` and the Markdown report.
Run it:

```bash
cd app/tools
python3 train_recall.py            # all four models (~10 min CPU)
python3 train_recall.py only parity-rotary   # retrain one; report regenerated from all JSONs
```

### Step 6.4 — the JS forward must match bit-for-bit

`app/src/core/recall.js` mirrors the NumPy forward operation-for-operation (float64).
The test `JS forward matches NumPy predictions on all samples` replays the embedded
episodes and asserts every prediction equals the trainer's — if you refactor either side
and they drift, this fails before anything user-facing breaks.

## The Verification

- Gradient checks pass (worst rel err < 1e-4) — they run automatically before training.
- Recall models reach ≥ 0.99 eval; parity-euler sits at ≈ 0.50 with loss ≈ 0.693.
- `npm test` replays all four models' samples with zero mismatches.
- The Arena tab shows both flavors answering recall correctly, euler pinned at chance on
  parity, and the training curves rendered from the JSONs.

:::lab{id="m7-trap-1" title="The Batch-Mean Trap"}
**Named trap:** summing per-episode gradients under a batch-*mean* loss (a 3× blow-up
when batch = 3 — our finite-difference checker caught exactly this on day one).

**Reproduce:** set `grads[k] = grads[k] / len(seqs)` off; the checker reports every
group off by exactly `1/batch`. The FD check's per-group report (`debug per parameter
group` in the workbook) localizes it in one run.

**Corrective derivation:** `L = (1/B)·Σ_b ℓ_b` ⇒ `∇L = (1/B)·Σ_b ∇ℓ_b`. Any place you
accumulate ∇ℓ_b but normalize L, divide the accumulation by B. Symptom signature:
*every* parameter group wrong by the *same* factor ⇒ a global scaling slip, not a
derivation bug.

**Self-check:** why is the FD check run on a batch of 4 episodes, not 1? (Batching is
where the bug lives — check the code you ship, not a debug simplified variant.)
:::

## What you learned

Outer-product states as linear-attention memories; width-2 mixing as the binding
mechanism (and why Mamba-3 could drop its conv); linear-vs-phase expressivity as the
sharp line between recall and parity; and the discipline of gradient checking before
training.

*Next: Part 7 — embed the built app into the portal, wire the sandbox controls, and
make GitHub Pages deploy it all.*
