# Mamba in Depth — Student Guide (content source)

## Before You Start — the 20-minute prep checklist

- [ ] Node.js 22+ and npm 10+ installed (`node --version` to confirm).
- [ ] Repository cloned or unzipped; `cd app && npm ci && npm test` — all green.
- [ ] `cd website && npm ci && npm run dev` opens the portal.
- [ ] You can open MambaLab at `/live-demo` and see six tabs.
- [ ] Python 3.10+ with NumPy available (only needed for Lab L5).
- [ ] A notebook (paper or digital) with three columns: *What I learned / What
      surprised me / Question I can't answer yet*.
- [ ] Progress page visited once — the tracker is now recording you.

**Audience.** Working engineers and technical leaders returning to study: the course
assumes you can read code and run commands; every ML concept is defined at first use.
**Time budget:** the 6-week self-paced track spends ≈ 5 hours/week (2 reading, 2 labs,
1 review); the 2-day workshop compresses the same modules into two 7-hour days — your
trainer's run-of-show lives in the Trainer Guide.

## Module summaries (one page each)

### M1 · The Quadratic Wall
**One sentence:** attention's cost grows with context squared and its KV cache grows
with context — every architecture decision downstream starts from this bill.
**Must be able to:** write the KV-cache byte formula; state what FlashAttention/GQA do
and do not change; place attention, linear attention, SSMs, and hybrids on the cost
map. **Do:** Worksheets m1-q1/q2; read Main Book Ch1.
**Note prompt:** *Which of my workloads is actually context-bound — and how would I
measure it?*

### M2 · State Space Foundations
**One sentence:** h′ = Ah + Bx, y = Ch — discretized per token; Δ and α = e^{aΔ} are
the memory dials. **Must be able to:** compute a half-life; explain Euler vs ZOH vs
trapezoid in one line each; read dt-init ranges as design intent. **Do:** Lab L1;
Worksheets m2-q1/q2. **Note prompt:** *What horizon does my use-case need, and what
Δ range does that imply?*

### M3 · The Duality Principle
**One sentence:** for time-invariant parameters, recurrence ≡ convolution ≡ parallel
scan — exactly, not approximately. **Must be able to:** state when the conv view
dies (selectivity), and why prefix scans make recurrences parallel. **Do:** Lab L2.
**Note prompt:** *Where have I confused "better complexity" with "faster here"?*

### M4 · Mamba: Selectivity
**One sentence:** input-dependent Δ/B/C turn the state into a learned memory policy —
write hard, forget fast, read by content. **Must be able to:** derive the write/forget
trade and the 1/horizon rule for Δ. **Do:** Lab L3; Worksheets m4-q1/q2.
**Note prompt:** *What would my model need to forget on purpose?*

### M5 · Mamba-2 & SSD
**One sentence:** scalar-A makes the unrolled SSM a semiseparable mask — attention's
shape — so training becomes chunked matmuls. **Must be able to:** name the
restriction and its price; explain chunk-size invariance and why it needs a
sequential reference test. **Do:** Lab L4; Worksheets m5-q1/q2.
**Note prompt:** *What invariant would I test first in a blocked numeric kernel?*

### M6 · Mamba-3: Inference-First
**One sentence:** trapezoid (accuracy + no conv), rotation (phase for parity), MIMO
(more FLOPs per byte) — three co-designed upgrades with cache consequences.
**Must be able to:** write the trapezoid recurrence; state why the cache grows
(bx_prev, Θ) and why conv state disappears; compute MIMO MACs. **Do:** Labs L5, L6;
Worksheets m6-q1..q3. **Note prompt:** *Which of my serving bottlenecks is bytes vs
FLOPs?*

### M7 · Training & Honest Evaluation
**One sentence:** initialization is memory design (log-uniform dt, A floors, BCNorm)
and every benchmark claim has a scope you must carry. **Must be able to:** run the
toy trainer and interpret the parity saddle; apply the five questions to any
benchmark table. **Do:** finish Lab L5; Worksheet m7-q1/q2. **Note prompt:** *Which
recipe in my current project is cargo-culted?*

### M8 · Hybrids, Deployment & the Frontier
**One sentence:** interleave attention into SSM stacks (≈6:1–9:1) to buy exact
retrieval back; treat layer placement as a serving decision. **Must be able to:**
fill the L7 decision diagram; audit a deployment memo against the Chapter 8
checklist. **Do:** Labs L7, L8; Worksheets m8-q1/q2. **Note prompt:** *Which of my
workloads needs needles — and where will they come from?*

## Note-taking that works here

Use the three-column notebook. After each module, write the **one-sentence summary**
above in your own words — if you cannot, re-run the tab, not the reading. Keep a
**numbers page**: every quantity you computed (half-lives, MACs, crossover lengths,
your trainer's accuracy) with the date and the machine — this page becomes your
personal "scope statements" habit-check from Chapter 7. Bring one **unanswered
question** per module to (cohort) discussion or to the issue tracker; the course
repository accepts lab-note excerpts as documentation PRs.

## Self-assessment checkpoints

After **M1–M3:** you can explain the quadratic wall, compute a memory half-life, and
say precisely when the convolution view breaks. If not — redo Labs L1/L2; they are
short.
After **M4–M5:** you can predict a selectivity ablation's effect before sliding it,
and write the SSD einsums with named indices. Checkpoint tasks: Worksheet m4-q2 and
L4 task 1, cold.
After **M6–M7:** you can state all three Mamba-3 pillars *with their cache/systems
consequences*, and you have personally watched a saddle escape in the trainer.
Final: Lab L8's audit, cold, in 30 minutes.

## Glossary quick reference

The main book's Appendix B carries the full glossary (selective SSM, SSD,
semiseparable, ZOH, exponential-trapezoidal, λ gate, MIMO/SISO, BCNorm, RoPE trick,
hybrid ratio, hardware lottery, Pitfall Trap Lab). The portal's search (Ctrl/⌘+K)
covers every occurrence across all documents — prefer it over re-reading.

## Post-course action plan (30/60/90)

**30 days** — deploy your fork to GitHub Pages (tutorial Part 7); run one real
long-sequence dataset (logs, audio features) through a toy SSM you train with the
L5 script as a template; write a one-page memo: *where does my system pay the wall?*
**60 days** — prototype a hybrid decision for one product surface: fill the L7
diagram with your workload, pick a ratio, and spec the serving gates (kernel
maturity, KV budget, TTFT target) before touching a model card. **90 days** — read
one new architecture paper per month with the five questions (Ch7), place it on the
taxonomy map (Ch1), and contribute one improvement — a test, a figure, a caveat —
back to this repository. Mastery is a loop, not a certificate.
