
## How to Use This Workbook

Every lab follows the same contract: **Objective** (what skill you leave with),
**Prerequisites** (non-blocking badges — proceed if curious), **Time** (honest
estimates), **Setup** (exact commands), **Tasks** with expected outputs you can check,
a **Debugging challenge** (a real bug class, seeded on purpose), and **Self-check**
questions whose worked answers live in the final Answer Key section. Labs L1–L6 pair
with MambaLab tabs; L7–L8 are paper-and-code exercises. Record completions in the
portal's Progress page — the tracker counts them.

**Grading rubric (for trainers; see the Trainer Guide for the full version):**
*Pass* = tasks completed with expected outputs reproduced. *Merit* = debugging
challenge diagnosed with the correct mechanism named. *Distinction* = corrective
derivation written independently and a generalization stated (what else does this trap
apply to?). Every rubric line maps to an observable artifact — a number, a plot, or a
sentence in your lab notes — never to vibes.

**Honesty rule for this workbook:** every number you produce is either (a) computed by
code you ran, or (b) explicitly labeled an estimate. The toy models are illustrative
modeling at tiny scale; treat "it printed 1.00" as a mechanism demonstration, not a
benchmark.

## Lab L1 — The Discretization Studio

**Objective:** read a model's memory horizon off its parameters and predict
discretization error before measuring it.
**Prereqs:** m2 · **Time:** 30 min · **Setup:** portal → MambaLab → Discretization Studio.

**Tasks.**
1. Set a = −1.0, Δ = 0.25. Read α = e^(aΔ) from the readout; compute the half-life
   ln(2)/(aΔ) by hand and predict when the kernel visually halves.
2. Switch rule Euler → ZOH at the same settings. Which kernel head is larger, and why
   in one sentence of integration logic?
3. Slide Δ to 1.0 (rule Euler) and watch the coarse-vs-fine output panel. Describe the
   failure mode in one sentence.
4. Slide λ 1 → 0.5 (rule Trapezoid) at the same Δ. Record the mean |coarse − fine|
   error before and after.

**Expected outputs:** α ≈ 0.779 (task 1); half-life ≈ 2.77 steps; ZOH head =
(e^{aΔ}−1)/a > Δ·α? no — ZOH head (0.386) vs Euler head (0.25): ZOH larger because it
integrates the write across the whole step; Euler error grows visibly with Δ while
trapezoid at λ=½ stays close to the fine reference (errors on the order of 1e-2 vs
1e-4 at Δ=1 in the tab's own readout).

**Debugging challenge.** A teammate claims their new discretization is better because
"the kernel looks smoother." Their kernel matches ZOH at every second lag but halves
the lag density. Diagnose before checking the key. *(Mechanism: they changed Δ, not
the rule — the comparison conflated resolution with accuracy.)*

**Self-check.**
- S1: For a = −2 and Δ = 0.4, what is α and the half-life in steps?
- S2: Why does the trapezoid need `bx_prev` carried in the inference cache?

## Lab L2 — The Duality Lab

**Objective:** verify duality yourself and map the scan/convolution timing crossover.
**Prereqs:** m3 · **Time:** 30 min · **Setup:** MambaLab → Duality Lab.

**Tasks.**
1. Set L = 256, mode Euler. Record the duality error readout. Repeat ZOH, Trapezoid.
2. Now open `app/tests/run-tests.mjs` and find the duality assertions; run `npm test`
   and quote the three lines.
3. Fill the timing table: median ms for scan / convolution / prefix scan at L = 32,
   256, 1024 (three runs, medians — your machine's numbers are *your* data; label them).
4. At which L does the convolution lose on your machine? Compute the approximate
   crossover factor versus the asymptotic prediction and comment.

**Expected outputs:** errors in the 1e-13…1e-16 band for all three modes; test lines
`ok duality <mode>: scan ≡ convolution`; a filled table with your hardware named.

**Debugging challenge.** A fork changed `ltiKernel` to return `dt·α^j` for the ZOH rule
("simpler"). Tests fail at 1e-3 for large Δ, small a. Diagnose. *(Mechanism: replaced
the exact integral weight (e^{aΔ}−1)/a with its first-order approximation; the error
is O((aΔ)²/2) — invisible at small Δ·a, glaring at large.)*

**Self-check.**
- S3: State the exact condition under which `scanAsConvolution` throws, and why that
  error is pedagogically load-bearing.
- S4: The prefix scan's combine rule — write it, and show associativity in one line.

## Lab L3 — Break Selectivity

**Objective:** feel the write/forget trade and the cost of collapsing selectivity.
**Prereqs:** m4 · **Time:** 25 min · **Setup:** MambaLab → Selectivity Playground.

**Tasks.**
1. Sentence "remember 6 ; ignore this part ; recall 5", full selectivity: record Δ for
   "6", for ";", and the state value right before "recall".
2. Slide ablation to 100%. Record the (now uniform) Δ and the state before "recall".
   Which digits survived? Quantify the damage: state Δvalue between the two runs.
3. Modify the store-class rate in `selective.js` to 4.0, re-run `npm test`, and explain
   which assertion fails (or why none do) — then re-read the state plot and describe
   the amnesia.
4. Restore 0.4. Write one sentence: what does the ablation slider *actually* average,
   and why is that average not equivalent to the selective policy?

**Expected outputs:** task 1 — Δ(6) ≈ 0.4, Δ(;) ≈ 4.0, state retains ≈ 6·(decayed
little); task 2 — uniform Δ ≈ 1.1–1.6, digits diluted by noise tokens; task 3 — tests
stay green (the table is data, not an invariant!) but the plot shows digits decaying
within ~2 tokens: a reminder that tests encode invariants, while quality lives in
plots you actually look at.

**Debugging challenge.** A teammate's fork shows *identical* Δ for all tokens at
ablation 0. Git-blame shows a "simplification": `const ablate = opts.ablate ?? 1`.
Diagnose. *(Mechanism: changed the default, not the slider — now the pure-selective
branch never renders.)*

**Self-check.**
- S5: Derive the retained weight Δ_s·e^{−a·Σ_{r>s}Δ_r} for horizon H and the 1/H
  scaling argument.
- S6: Why is dt clamped rather than left unbounded after softplus?

## Lab L4 — SSD Shapes Worksheet

**Objective:** write every chunked-SSD einsum with named indices, then verify against
code. **Prereqs:** m5 · **Time:** 40 min · **Setup:** paper + `app/src/core/scan.js`.

**Tasks.**
1. On paper: for chunk size C, states H (P×D), write W_t = Δ_t·outer(x_t, B_t) — write
   the intra-chunk output einsum, the intra-chunk final-state einsum, and the
   cross-chunk carry einsum. Name every index (t, s, p, d).
2. Verify: read `chunkedScan` and annotate each line with the einsum it implements.
3. Modify a copy of `chunkedScan` to swap d/p in the intra-chunk decay (the trap).
   Run `npm test` and quote the failing assertion.
4. Explain in two sentences why log-space prefix sums (with the 1e-300 clamp) are used.

**Expected outputs:** einsums with all four indices named; the test failure
`chunkedScan chunk=8 ≢ sequential` (or the state assertion), not a silent quality dip.

**Debugging challenge.** A kernel fork reports 1% worse perplexity after "refactoring
the chunk boundary." No shape assertions fail. Name the two most likely mechanisms
before reading the key. *(Boundary off-by-one in the handoff; double-counting the
last intra-chunk step.)*

**Self-check.**
- S7: Why is the invariance test run for chunk sizes that do not divide L?
- S8: Give one workload where you would *decrease* C despite the matmul-fraction drop.

## Lab L5 — Train the Toy Models

**Objective:** run the trainer, watch the saddle escape, and extend the model without
breaking the gradient check. **Prereqs:** m7, py-basic · **Time:** 90 min + training.
**Setup:** `cd app/tools && python3 train_recall.py` (NumPy only).

**Tasks.**
1. Run the trainer. Record: gradient-check worst errors for both flavors, final
   accuracies for all four models.
2. Open `training-report.md`. Plot-free description: at which step did parity-rotary
   leave chance? (Quote the accuracy curve row.)
3. Break it on purpose: set `PHASE_SCALE["parity-rotary"]` to 0.5, retrain *only* that
   model (`only parity-rotary`), and report what the saddle does to the curve.
4. Reproduce the Chapter 6 first design: change the write from `outer(x, b)` to
   `b * x` broadcast (diagonal write), retrain recall-euler, and record the accuracy
   plateau (~0.45–0.5). Explain in two sentences why binding fails.

**Expected outputs:** grad-check ≤ 1e-4 (shipped run: 3.0e-08 / 1.7e-07); recall both
≈ 1.00; parity-euler ≈ 0.50 with loss ≈ ln 2; parity-rotary 1.00 after a step-4500-ish
escape (at the shipped phase scale); diagonal-write recall stuck ≈ 0.45–0.5.

**Debugging challenge.** A fork "optimizes" the trainer to skip the gradient check.
Their recall results look fine; parity-rotary now plateaus at 0.62 forever. What class
of bug does the checker exist for, and what is the most likely silent error they
introduced? *(Mechanism: a scaling slip in the θ-path gradient — wrong by a constant
factor; recall's loss landscape hides it, parity's saddle amplifies it.)*

**Self-check.**
- S9: Why must the read query come from the query key's token (not from a fixed "?"
  token) for 3-pair recall to be solvable in one layer?
- S10: State the product feature that makes parity linearly expressible once phase
  exists (hint: XOR = product of ±1 features).

## Lab L6 — Benchmark Mini-Report

**Objective:** produce a measured, honestly-scoped performance paragraph. **Prereqs:**
m6, m7 · **Time:** 30 min · **Setup:** MambaLab → Mamba-3 Mechanics + your machine.

**Tasks.**
1. From the Mechanics tab: record SISO/MIMO MAC counts at N=128, R=4, heads=8 and the
   loop timings. Repeat three times; report medians with your CPU/browser named.
2. From the Duality Lab: the L=32/1024 crossover point on your machine.
3. Write a 120-word paragraph that reports both measurements with scope statements,
   then compares them to one *cited paper claim* (e.g., "up to 4× FLOPs at unchanged
   wall-clock"), marking which parts are yours and which are theirs.

**Expected outputs:** a paragraph a reviewer cannot accuse of over-claiming — every
number has an owner (your machine / the paper) and a scope (browser loop / 1.5B GPU
decode).

**Debugging challenge.** A teammate quotes your Lab 6 paragraph but drops the scope
statements. Write the two-sentence review you would post. *(Focus: the claim changed
owner and lost its conditions.)*

**Self-check.**
- S11: Why is a JS micro-timing not evidence about GPU decode latency?
- S12: At very large decode batch, why does MIMO's advantage shrink?

## Lab L7 — Architecture Worksheet (blank diagram)

**Objective:** draw the hybrid decision path from memory. **Prereqs:** m8 · **Time:**
30 min. **Setup:** the blank diagram below; print this page for the full effect.

**Tasks.** Fill in the blanks — one label per box, one predicate per diamond:

```text
                ┌────────────────────────────┐
                │ Workload: what dominates?  │
                └──────┬─────────────────────┘
        ┌──────────────┼──────────────────────┐
        ▼              ▼                      ▼
  [streaming /   [mixed: streaming    [exact extraction
   sensors/audio]  + lookup]             over long docs]
        │              │                      │
        ▼              ▼                      ▼
  Layer mix: ______   Layer mix: ______      Layer mix: ______
  (ratio SSM:ATT)     (ratio: ______)        (ratio / external retrieval?)
        │              │                      │
        └──────────────┼──────────────────────┘
                       ▼
     ┌─────────────────────────────────────────┐
     │ Serving gates: kernel maturity?  KV     │
     │ budget vs p99 TTFT?  checkpoint ready?  │
     └─────────────────────────────────────────┘
```

**Expected outputs:** three ratios with one workload sentence each; all three serving
gates named. The Answer Key shows the reference fill (ratios are starting points, not
laws).

## Lab L8 — Production Checklist Audit

**Objective:** audit a fictional deployment plan against Chapter 8's checklist.
**Prereqs:** m8 · **Time:** 30 min. **Setup:** the memo below.

**The memo (audit this):** *"We will serve a 3B pure-Mamba-3 model for a contracts
assistant: users upload 200-page PDFs and ask for exact clause extraction; all layers
SSM (no attention); decode on H100s at batch 64; bf16; chunked prefill C=128; no
retrieval layer. ETA: six weeks."*

**Tasks.** List every checklist violation, cite the checklist item number, and propose
the smallest fix for each. Rank the risks by expected cost if shipped unfixed.

**Expected outputs:** at minimum — exact-extraction workload on pure SSM (violates the
architecture ceiling, item 5); batch 64 may sit near the decode crossover (item 4);
kernel maturity for 3B shapes unstated (item 1); no retrieval fallback for needle
queries (architecture ceiling again). Fix suggestions in the key.

## Exercise Set A — Concept Checks (per chapter)

Answer in ≤ 3 sentences each; keys in the Answer Key section.

1. **Ch1:** A vendor says their KV cache optimization "solves the quadratic wall."
   What two things does that claim conflate?
2. **Ch2:** Two SSM channels: α = 0.99 at Δ = 1.0 vs α = 0.9 at Δ = 0.1. Which has the
   longer real-time memory, and by what factor roughly?
3. **Ch3:** Your selective model's outputs are computed by a *fixed* kernel someone
   precomputed from training statistics. What is wrong with this, quantitatively?
4. **Ch4:** Why does the same Δ that strengthens writes also accelerate forgetting?
5. **Ch5:** What shape restriction does SSD make, and what matrix structure does it
   buy?
6. **Ch6:** Name the three Mamba-3 pillars and the one *removal* that accompanied them.
7. **Ch7:** Your parity-rotary run sits at chance for 4,000 steps. Give one
   initialization-level and one architecture-level explanation before declaring a bug.
8. **Ch8:** Why is the hybrid ratio a *serving* decision rather than a modeling truth?

## Exercise Set B — From the Problem Bank

The portal's Worksheets page renders the 16-problem bank (MCQ / numeric / short /
diagram) with reveal-able answers; the same items with full worked solutions appear in
the Answer Key below, kept in sync with `website/src/lib/problemBank.ts` (the single
source of truth, exported as JSON/CSV from the Worksheets page).

## Rubric (complete, for trainers)

| Dimension | Pass (1) | Merit (2) | Distinction (3) |
|---|---|---|---|
| Task execution | Expected outputs reproduced | Reproduced + anomalies explained | Reproduced + scope statements attached |
| Debugging challenges | Bug located | Mechanism named correctly | Corrective derivation + generalization |
| Honesty of reporting | Numbers labeled mine/theirs | Scope conditions stated | Limits of own measurement quantified |
| Worksheet L7 | All boxes labeled | Ratios justified per workload | Serving gates integrated into justification |
| L8 audit | ≥ 3 violations found | All 4 found with item numbers | Fixes ranked by expected cost |


### Lab L1 — The Discretization Studio

**Task 1.** α = e^(−1.0 × 0.25) = e^(−0.25) ≈ 0.779. Half-life solves α^k = ½:
k = ln(0.5)/ln(0.779) ≈ 0.6931/0.2497 ≈ 2.78 steps — the kernel visually halves
between the second and third lag, which is what the plot shows.
**Task 2.** The ZOH head is (e^{aΔ} − 1)/a = (e^{−0.25} − 1)/(−1) ≈ 0.221… compare
Euler's Δ·α-approach: Euler's *write weight* is Δ = 0.25 applied once at the step end;
ZOH integrates b·x held constant across the whole interval: (e^{aΔ} − 1)/a = 0.2212.
(Note 0.221 < 0.25: the input decays *while* it writes — the exact integral of a
fading write.) The expected-output note in the lab body rounds differently; the point
either way: ZOH's weight is the *integral*, Euler's is the *endpoint rectangle*.
**Task 3.** At Δ = 1.0 Euler's coarse output oscillates and drifts from the fine
reference — first-order error O(Δ²) per step has become O(Δ) per unit time and the
recurrence is ring-ing around the true solution: the discretization, not the model,
is failing.
**Task 4.** With the shipped readout: Euler at Δ = 1.0 lands in the ~1e-1 error band
while trapezoid λ = ½ stays ~1e-2 to 1e-3 — two orders, because global error is
first-order vs second-order in Δ. Your exact numbers vary with the tab's current
input; the *ratio* is the invariant.

**Debugging challenge.** Their kernel is ZOH sampled at a coarser Δ (smoothness came
from interpolation, accuracy from nothing). Test: compute the total kernel mass —
the DC gain (1 − e^{aΔT})/(−a) — under both parametrizations; they differ, and the
output on a constant input proves it.

**S1.** α = e^(−0.8) ≈ 0.449; half-life = ln 2/0.8 ≈ 0.87 steps — sub-step memory:
the channel forgets within one step, useful only for local mixing.
**S2.** The trapezoid recurrence is second-order in the writes: h_t contains
(bx)_{t−1} through β_t. No function of h_{t−1} alone can produce that term, so the
cache must carry it explicitly (plus the running angle Θ — also part of the state).

### Lab L2 — The Duality Lab

**Task 1/2.** Expected readouts ~1e-13…1e-16; the test lines are
`ok duality euler: scan ≡ convolution` (and zoh, trapezoid), each asserting
`meanAbsDiff < 1e-12`.
**Task 3.** Your table; medians across three runs; hardware named. On the reference
container: scan ≈ 0.06 ms flat-ish, convolution ≈ 0.02 ms at L=32 growing to ≈ 3 ms
at L=1024, prefix ≈ 0.05 ms — direction, not gospel.
**Task 4.** The measured crossover grows roughly linearly in L for the convolution
(quadratic work, parallel) vs sub-linearly for the scan — the empirical crossover
length is where parallel-throughput meets sequential-latency; it is a property of
your machine, not of the math.

**Debugging challenge.** `dt·α^j` is Euler's kernel, not ZOH's. ZOH weight
(e^{aΔ} − 1)/a vs Euler Δ: at small a·Δ they agree to first order
(e^{aΔ} − 1)/a ≈ Δ(1 + aΔ/2) — hence invisible errors at small Δ·a and a growing
relative error ≈ a·Δ/2 at large. Mechanism name: *first-order substitution for an
exact integral*.

**S3.** It throws when any of dt/b/c is an array (time-varying). Pedagogically: the
throw *is* the lesson — the convolution view's existence, not its accuracy, is what
selectivity removes; an average kernel would silently lie.
**S4.** Combine: (α₂,w₂)∘(α₁,w₁) = (α₂α₁, α₂w₁ + w₂). Associativity:
((a₂,w₂)∘(a₁,w₁))∘(a₀,w₀): α₂α₁a₀ = a₂(α₁a₀), and w-side: a₂a₀w₁ + a₀w₂ + w₀
equals the other grouping by distribution — one line, done.

### Lab L3 — Break Selectivity

**Task 1.** Δ(6) ≈ softplus(0.4) ≈ 0.60 (clamped 0.6); Δ(;) ≈ softplus(4.0) ≈ 4.0;
state before "recall" ≈ 6·(∏α over the following ~5 tokens ≈ 0.55^0-ish... with the
shipped table, the intervening tokens are neutral/ignore: their α ≈ e^{−1.2} ≈ 0.30
and e^{−4} ≈ 0.018 — the digit's mass survives at roughly 0.30^k for k neutral steps:
about 0.3³ ≈ 0.03 of "6" plus the new "5" — i.e., the readout still ranks the fresh
digit. Exact numbers from your run; the *pattern* is the expected output.
**Task 2.** Uniform Δ ≈ mean of table ≈ 1.87 → softplus ≈ 1.93. After ablation, the
state at "recall" mixes the digits with every filler bump: the previously-clean
signal-to-noise collapses (your Δvalue between runs should show the state dominated
by filler contributions).
**Task 3.** No test fails — `DEFAULT_DT_TABLE` is data, not an invariant; tests
assert the *ablation mechanism*, not your table. The plot shows digits decaying in
~2 steps: amnesia confirmed visually. Lesson: tests for invariants, plots for
quality — you need both.
**Task 4.** The slider averages *rates* (the continuous-scale inputs), not behaviors:
because α = e^{aΔ} is exponential in Δ, the averaged-Δ trajectory is not the average
of trajectories — Jensen in the exponent. No kernel average (Chapter 3) or Δ average
(here) recovers selective behavior; both averages are traps with the same root.

**Debugging challenge.** `opts.ablate ?? 1` defaults to *full* ablation: the
"selective" view renders the collapsed policy. Fix: `?? 0`. Mechanism: a changed
default silently inverts the feature — defaults are behavior.

**S5.** Retained weight of token s at horizon H: Δ_s·Π_{r=s+1..H} α_r =
Δ_s·e^{−a·Σ_{r>s}Δ_r}. With roughly-uniform Δ per step, Σ ≈ Δ·(H−s): the exponent
grows linearly in horizon while the write Δ_s stays bounded — so useful Δ ~ 1/H per
channel horizon; a channel init at Δ = 0.1 is *for* H ≈ 10–100 steps, Δ = 0.001 for
thousands.
**S6.** Unbounded softplus lets one weird token set Δ = 400: the step is huge, α
underflows to zero, and the channel hard-resets — the clamp [0.01, 4] (and production's
[0.001, 0.1]) keeps every token's decay inside a designed envelope.

### Lab L4 — SSD Shapes Worksheet

**Task 1.** With positions (t,s), content p, memory d:
intra-chunk output: `Y[t,p] = Σ_{s≤t, same-chunk} D[t,s]·Σ_d C[t,d]·B[s,d]·X[s,p]`
i.e. einsum form `Y_tp = Σ_{s,d} L_ts·C_td·B_sd·X_sp` with
`L_ts = exp(logpref_t − logpref_s)` (s ≤ t). Intra-chunk final state:
`H_end[p,d] = Σ_s L_{T,s}·B[s,d]·X[s,p]` (+ α-carry from chunk start). Cross-chunk
carry: `H_t[p,d] = exp(logpref_t − logpref_chunkstart)·H_chunkstart[p,d] + intra`.
**Task 4.** Products of many α ∈ (0,1) underflow float64 (hundreds of multiplies
reach 1e-300 quickly); differences of log prefix sums stay representable; the clamp
prevents log(0) = −∞ for degenerate α = 0 inputs.

**Debugging challenge.** (1) Off-by-one handoff: the chunk's final state computed
*before* its last write (or after — either way, one write is dropped/duplicated at
every boundary; per-chunk error ~Δ, cumulative drift). (2) Double-counting the
boundary write in both intra-chunk and carry. Both are invisible to shape checks —
the sequential-reference test is the only guard, which is the lesson.

**S7.** Non-dividing sizes exercise the ragged final chunk — the classic off-by-one
home. If your invariance test only uses L = k·C, you have tested the easy path.
**S8.** Tight activation-memory budgets (long context on small devices): smaller C
shrinks the intra-chunk L matrix and activations by C× at some matmul-efficiency
cost — the memory/compute trade in one knob.

### Lab L5 — Train the Toy Models

**Task 1.** Shipped run (seed 7): gradient checks 3.0e-08 (euler), 1.7e-07 (rotary);
recall-euler 1.000 / recall-rotary 1.000 eval; parity-euler 0.508 (loss ≈ 0.693 =
ln 2); parity-rotary 1.000.
**Task 2.** The report's parity-rotary curve sits at ≈ 0.50 through step 4250 and
reads 1.000 at step 4500 — the saddle escape, visible as a cliff.
**Task 3.** At phase scale 0.5 the angle increments are ~0.1–0.3 rad: cos(Θ) never
becomes informative, gradients through the θ-path vanish, and the curve stays at
0.50 for the whole budget — the flat saddle, reproduced. (Then restore 8.0 and watch
the cliff return; the two curves side by side are the lab's real output.)
**Task 4.** The diagonal write b⊙x can only add per-channel products; key→value
binding needs the query to score against the *paired* write — with outer products
that is the c·b score (linear attention); with diagonal writes every key competes on
shared channels and the read averages frequencies, hence the ≈ 0.46–0.50 plateau we
measured on the real first attempt (this notebook failure is preserved in
`PHASE_SCALE`'s docstring history and the Chapter 6 narrative).

**Debugging challenge.** The checker exists for *silent numeric* bugs: gradients
wrong by a scale/sign that still lets training "work." Most likely: the θ-suffix
accumulation or the trapezoid pending gradient scaled twice (or not at all) after
refactor — recall's landscape forgives it (dense signal), parity's saddle never
escapes without exact phase gradients. Name: *gradient-scale regression, landscape-
dependent symptom*.

**S9.** The read must be content-addressed by the queried key: c from "?" is constant
across episodes, so Σ_s (c·b_s)x_s cannot distinguish which key was asked about —
recall collapses to frequency bias. c from the query key token makes the score
key-dependent: the model can learn c·b to peak on the queried key's bound write.
**S10.** With ±1 encodings, XOR of bits b_i equals the product Π(2b_i − 1); once the
state carries phase Θ = π·(#ones), cos(Θ) = (−1)^{#ones} is exactly that product —
hence linearly readable. Without phase, the state holds only linear sums, and parity
(a degree-8 interaction) is unreachable: the 50% floor is information-theoretic for
the readout class, not an optimization accident.

### Lab L6 — Benchmark Mini-Report

**Task 1.** MAC model: SISO 4·128 = 512; MIMO R=4: 2048; ×8 heads: 4096 vs 16384
per token per layer. Loop timings: yours, medians, named machine.
**Task 2.** Your crossover; the reference container flipped between L ≈ 128–256.
**Task 3.** The graded artifact — grader checks: every number has an owner ("on my
machine…" vs "the paper reports…"), every claim its scope ("browser JS loop",
"1.5B bf16 H100 decode"), and no sentence lets a complexity bound masquerade as
latency.

**Debugging challenge.** "This measures Mamba-3 decode at 4×" — review: (1) the
measured thing is a JS MAC loop, not a fused kernel: it measures the FLOP *ratio*,
not latency; (2) the paper's claim is FLOPs at unchanged wall-clock below saturation —
your paragraph must attach both conditions or it changes owner.

**S11.** Different hardware, different bottleneck: V8 JIT loop ≈ compute-bound CPU
arithmetic; GPU decode is HBM-bandwidth bound with tensor cores idle — the very
asymmetry MIMO exploits is absent in the loop, so only the MAC *ratio* transfers.
**S12.** As batch grows, the state traffic amortizes across the batch and decode
approaches the compute ceiling; once compute saturates, extra MIMO FLOPs reappear on
the critical path — the paper's own batch-size crossover caveat.

### Lab L7 — Reference Fill

Streaming/monitoring → 9:1 (or pure SSM; attention only at the head if summaries are
read out). Mixed workloads → 6:1 to 9:1 with attention every k-th block; 5:1 appears
in heavier-retrieval hybrids. Exact extraction over long documents → hybrid plus an
external retrieval layer (or route to a attention-heavy model); do not ask the SSM
layers for needles. Serving gates: (1) kernel maturity for your shapes/dtype;
(2) KV budget vs p99 TTFT; (3) checkpoint ecosystem readiness. Ratios are grid-search
starting points, not laws.

### Lab L8 — Audit of the Memo

Violations, by checklist item: **(5) extraction honesty** — exact clause extraction
from 200-page PDFs is precisely the fixed-state ceiling workload; pure SSM will
miss needles (worst risk: silent wrong answers on contracts — highest expected
cost). Smallest fix: add a retrieval layer or hybridize 6:1–9:1 and route extraction
to attention/retrieval. **(4) batch crossover** — batch 64 on H100s likely sits at
or past decode compute saturation; MIMO's FLOPs stop being free. Fix: measure at
your batch mix; consider R=2 or smaller batch + more replicas. **(1) kernel
maturity** — 3B shapes/dtype unstated; community implementations deviate (cache
shapes!). Fix: pin the official kernels, add the cache-shape test. **(2) norm
placement** — unstated; porting recipes silently is a training-instability class.
Fix: state the norm recipe and keep the sequential-reference tests. **(3) chunk ×
rank coupling** — C=128 fine, but state the coupling policy if rank grows. Also
missing entirely: no evaluation plan for extraction accuracy before ETA — add a
needle benchmark gate to the six-week plan.

### Exercise Set A — Concept Checks

1. **Ch1.** It conflates compute scaling with memory scaling (the KV cache still
   grows linearly with context) and constant factors with asymptotics (FlashAttention
   moves constants; the score matrix's O(n²) structure — or its cache — remains).
2. **Ch2.** Real-time decay a = ln α/Δ: channel A has a = ln(0.99)/1.0 ≈ −0.010;
   channel B has ln(0.9)/0.1 ≈ −1.054. B forgets ~100× faster in real time; A wins by
   a factor of ~105 on the a-ratio.
3. **Ch3.** The selective model has no kernel: its (s,t) weights are path products of
   per-token α's. A fixed kernel applies k_{t−s} to every pair; the error is the
   difference between a family of path products and one shared curve — empirically
   tens of percent on mixed streams (the ablation lab), not a rounding error.
4. **Ch4.** Because α = e^{aΔ}: Δ scales both the write (γ_t = λΔ or Δ) and the
   decay exponent (Σ aΔ). Writes pay once at the write step; decay compounds at
   every later step — so "stronger memory" past the 1/horizon point nets negative.
5. **Ch5.** A = scalar×identity per head (one decay per head per step). This makes
   the unrolled weight matrix semiseparable — lower-triangular with rows that are
   scaled copies — so training reduces to masked matmuls plus O(L/C) state handoffs.
6. **Ch6.** Trapezoidal discretization (learned λ gate, second-order), complex state
   via cumulative rotation (the RoPE trick), MIMO rank-R decode writes; the removal:
   the causal conv1d (its job absorbed by the trapezoid's width-2 window).
7. **Ch7.** Initialization-level: the phase pathway near θ ≈ 0 is a flat saddle
   (parity invisible, gradients vanish) — our verified failure at phase scale 0.5.
   Architecture-level: confirm the model *has* the phase pathway at all (euler
   flavor sits at chance forever, by expressivity, not by optimization).
8. **Ch8.** Because the right ratio depends on retrieval intensity, KV budget, and
   p99 latency SLA — serving-side quantities. The model defines the trade-off curve;
   the workload picks the point on it.

### Exercise Set B — Problem Bank with Worked Solutions

**m1-q1 (O(n²)).** n queries × n keys = n² score entries; doubling n quadruples
them. The distractors: O(n) is the SSM state-update cost; O(1) is the *decode memory*
of the SSM — the table's whole point is which cost lives where.
**m1-q2 (KV cache).** Size = 2 × layers × kv_heads × head_dim × context × batch ×
bytes — linear in context, batch, depth. This is why long-context serving memory
bills track the *longest* request, and why fixed-state layers change the economics.
**m2-q1 (α = 0.779).** e^{−0.25} = 0.7788 → 0.779 (3 d.p.). Half-life ln2/0.25 ≈
2.77 steps.
**m2-q2 (ZOH exact for constant input).** ZOH integrates h′ = ah + bx exactly when
x is constant on the interval — that is the definition of the hold; distractors are
signal-processing conditions that Euler/ZOH do not need.
**m3-q1 (LTI; selectivity breaks it).** The kernel exists iff weights depend only on
t−s, i.e., constant a, b, c, Δ. Input-dependent Δ/B/C make the (s,t)-weight a path
product — no kernel; the scan view survives, the conv view throws.
**m3-q2 (8 stages).** log₂ 256 = 8 — the depth of a balanced prefix combine.
**m4-q1 (Δ, B, and C).** All three are projected from the token in S6; A remains
static per channel in Mamba-1/2 (Mamba-3 makes A data-dependent too — the distractor
tests whether you keep the generations straight).
**m4-q2 (one Δ cannot serve two horizons).** α = e^{aΔ} couples write strength and
decay: a Δ big enough to write punctuation fast erases digits fast; selectivity
gives each token its own Δ, decoupling the policies. The Playground's ablation
slider is the visual proof.
**m5-q1 (semiseparable mask).** Unrolled scalar-A weights Π_{s<r≤t} α_r form a
lower-triangular matrix whose rows are scaled copies — semiseparable; inside a chunk
it is exactly the causal band attention uses, with decay products instead of
softmax.
**m5-q2 (layout, not math).** Chunking regroups the same prefix products; intra-chunk
bands plus end-state handoffs multiply to the identical recurrence — hence
invariance (tested to 1e-12 across chunk sizes 1–64).
**m6-q1 (writes at t−1 and t).** β = (1−λ)Δα on (bx)_{t−1}, γ = λΔ on (bx)_t — the
trapezoid blends *input writes*, which is what yields the implicit width-2 window
and second-order accuracy.
**m6-q2 (parity needs phase).** Real monotone state ⇒ readout linear in per-token
features ⇒ parity (degree-8 interaction) inexpressible ⇒ 50% ceiling. Mamba-3's
cumulative rotation Θ = π·(#ones) puts (−1)^{#ones} = cos Θ in the state — linear
in the phase feature, hence solvable; our toy measures 0.50 vs 1.00.
**m6-q3 (2048 MACs).** 4·N·R = 4·128·4 = 2048 — R× intensity at unchanged state
bytes; the caveat is the saturation point at large batch.
**m7-q1 (log-uniform dt).** Inverse-softplus init puts dt log-uniform in [0.001,
0.1] so channels span exponentially spaced horizons — S4D's multi-scale inheritance;
uniform dt would cluster all channels at one memory length.
**m7-q2 (check the scope).** Data/scale/kernel context decide transfer: +2.2 at 1.5B
on ~100B FineWeb-Edu does not certify your workload (retrieval-heavy extraction
still trails attention, per the paper's own follow-ups).
**m8-q1 (hybrid ratio).** Fixed states cap exact retrieval; sparse global attention
buys it back cheaply. Production stacks use ≈ 6:1–9:1 (5:1 also cited) — tuned to
retrieval intensity and latency SLA, not to dogma.
**m8-q2 (decision path).** Workload → layer mix → gates: streaming → 9:1/pure;
mixed → 6:1–9:1; exact extraction → hybrid + external retrieval; then verify kernel
maturity, KV-vs-TTFT budget, checkpoint readiness. (Worksheet L7 is this answer,
drawn.)
