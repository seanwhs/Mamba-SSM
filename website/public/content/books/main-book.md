
## Introduction — How to Use This Book

This book teaches the Mamba family of selective state space models from first principles
to production judgment. It assumes you can read code and are willing to run it; it does
not assume a machine-learning degree. Every chapter follows the same contract: you will
learn **what** a mechanism is, **why** it matters, **when** to reach for it (and when not
to), and **how** it works in practice, with runnable code from MambaLab — the reference
application that ships alongside this book and lives at the `/live-demo` route of the
course portal.

Three tools make the reading active. First, the **Four-Question Framework**: every major
concept opens with a What/Why/When/How panel, so you always know where you are on the
map before descending into detail. Second, the **Pitfall Trap Labs**: named, reproducible
mistakes with corrective derivations and self-checks — because knowing what *breaks* is
half of engineering judgment. Third, the **rigor modes**: this book is written once, in
layers. In the online reader you can filter to *Applied*, *Standard*, or *Deep-Dive*
depth; in print, the deeper layers appear as labeled boxes you can skip without losing
the thread. Nothing is duplicated for different audiences — that is the point of
author-once, filter-at-render.

The companion **Workbook** contains the labs this book references (L1–L8), exercise sets
per chapter, and complete worked answer keys. The **Student Guide** condenses the whole
course into one-page module summaries with preparation checklists, and the **Trainer
Guide** maps the same material onto a two-day workshop or a six-week cohort. You do not
need any of them to read this book — but you will get more out of the math if you let
MambaLab put sliders on it.

A word on honesty, because this field needs it. Claims that come from the Mamba-3 paper
(trapezoidal discretization, rotary complex state, MIMO decode, the benchmark deltas at
1.5B parameters) are attributed to the paper and cited in Appendix C. Everything computed
inside MambaLab — the toy models, the browser timings, the accuracy curves — is
illustrative modeling on synthetic data at a deliberately tiny scale, and it is labeled
that way every time it appears. The distinction between *someone's reported measurement*
and *something you can verify yourself* is, in the end, the most important thing this
book teaches.

## Chapter 1 — The Quadratic Wall

:::fourq
  what="The scaling behavior that makes dense self-attention expensive as sequences grow: O(n²) attention computation plus a key-value (KV) cache that grows with context."
  why="Because every long-context decision — chunking a codebase, pricing a RAG pipeline, choosing a model for streaming sensors — is downstream of this wall. If you misjudge it, you either overpay for context you do not need or ship a system that falls over at real lengths."
  when="The wall binds when context is long and mostly low-relevance. It does not bind for short prompts, and well-engineered attention variants (FlashAttention, GQA, paged KV) move the constant factors even though the asymptotics stay."
  how="This chapter measures the wall from first principles, inspects the KV cache byte algebra, and builds the exact table you will use in Chapter 8 to decide between attention-heavy and recurrence-heavy architectures."
:::

### 1.1 Attention's price curve

In 2017, "Attention Is All You Need" replaced recurrence with a mechanism that lets every
token look at every other token directly. That direct access — connect a pronoun to its
subject, a conclusion to a premise from three sections back — is why Transformers took
over sequence modeling, and it is bought with a compute bill that grows with the *square*
of sequence length. Each of the n query tokens scores itself against all n key tokens,
so the score matrix alone holds n² entries before any of them are turned into a mixture.

Quadratic growth is deceptively gentle at the lengths most people demo with. Doubling a
2,000-token prompt to 4,000 tokens costs about 4× the attention compute, which a modern
GPU absorbs without complaint. The same ratio at 100,000 tokens — a modest codebase, a
long contract, an afternoon of sensor logs — is a 2,500× increase over a 2K baseline, and
suddenly you are choosing between chunking strategies and rented accelerators. The wall
is not that attention stops working; it is that its cost model silently changes your
architecture decisions for you if you let it.

![Attention FLOPs versus context length on log axes — the quadratic wall as a measured curve, not a slogan.](images/fig-quadratic-wall.png)

The figure above plots attention FLOPs against context on logarithmic axes; the straight
line *is* the exponent two. MambaLab's version of this chart (the Duality Lab timing
panel) lets you measure an analogous curve in your own browser for the SSM's two views —
a habit worth keeping: never adopt a complexity claim you have not plotted once.

### 1.2 The KV cache: memory you pay per token

Compute is only half of the wall. During autoregressive generation a Transformer keeps
the keys and values of every previous token in memory so each new token does not recompute
the entire history — the KV cache. Its size is
`2 × layers × kv_heads × head_dim × context × batch × bytes`. For a 7B-class model at
32k context and batch 8 in fp16, that is comfortably tens of gigabytes before the weights
are counted. Unlike the weights, it scales with *your traffic's context*, so the memory
bill tracks the longest thing any user does, not the average.

The engineering responses to the cache are real and worth respecting: FlashAttention
reorders the computation so the quadratic score matrix never lands in HBM; grouped-query
attention shrinks the KV width; quantized and paged caches squeeze more context per
gigabyte. But notice what these are: refinements to the *terms* of the wall, not
refutations of it. The cache still grows with every token of context, and paged-attention
style systems are, in a sense, databases of everything the model has ever read in that
session.

:::keyconcept
  title="The architectural question behind the wall"
Must an intelligent system keep an increasingly large representation of everything it has
seen — or can it learn to maintain a sufficiently useful *state* instead? The first answer
is the Transformer's bet; the second is the recurrent bet this book develops. Most real
systems, you will conclude by Chapter 8, want both.
:::

### 1.3 The recurrence re-run, and why 2017's objections no longer hold

The pre-2017 RNNs failed for concrete reasons: vanishing gradients through long chains,
and a sequential dependency that made training unparallelizable on the GPUs of the day.
Neither objection disappears lightly, and both are exactly what the modern state space
line attacks. Structured state space models (S4 and successors) fixed the gradient
problem with mathematics that keeps long-range gradients intact by construction; the
parallel scan and, later, the SSD chunked algorithm fixed the parallelism problem so
thoroughly that training is now scheduled as tensor-core matmuls.

That is why the recurrence comeback is not nostalgia. The 2020s' SSMs keep two properties
attention lacks: their sequence-mixing computation scales linearly with length, and
their decoding memory is a *fixed-size state* rather than a growing cache. The trade —
compressed memory versus exact retrieval — is the axis this entire book lives on, and
Chapter 4's selectivity is the mechanism that makes the compression learnable rather
than fixed.

:::rigor{level=standard}
A note on asymptotic honesty: "linear complexity" describes the sequence-mixing
computation, not total model FLOPs. The feed-forward layers, embeddings, and output head
remain O(n) per token, and kernel efficiency decides whether linear-time *runs* faster
than a well-engineered quadratic one at your length. Every performance claim in this
book carries its scope with it; treat any claim that does not as marketing.
:::

### 1.4 The taxonomy you will use for the rest of the book

By the end of Chapter 2 you will be able to place every model you meet on a small map.
**Attention** (quadratic compute, growing cache, exact retrieval). **Linear attention**
(quadratic tensor contraction reordered into running sums; a fixed-size state that is a
key-value memory). **State space models** (a decay-based fixed-size state from control
theory; S4 made it trainable at scale; Mamba made it selective). **Hybrids** (attention
layers interleaved into SSM stacks at ratios like 6:1, buying exact retrieval back where
it is worth it). The Mamba family is the SSM branch's current frontier — Mamba-1 for
selectivity, Mamba-2 for the duality that made training cheap, Mamba-3 for an
inference-first redesign — and the next seven chapters walk that branch in order.

## Chapter 2 — State Space Foundations

:::fourq
  what="A state space model (SSM) is the discrete cousin of a linear dynamical system: an input writes into a hidden state through B, the state persists through a decay A, and an output is read from the state through C."
  why="Because it is the atom of everything in this book — Mamba is a *selective* SSM, SSD is the *structured* SSM's training algorithm, Mamba-3 is a *re-discretized* SSM. Fluency in this one equation is fluency in the whole family."
  when="Reach for plain SSMs when a signal is continuous, long, and streaming — audio, sensors, telemetry. For language you will need selectivity (Chapter 4), because tokens are not interchangeable samples of a smooth signal."
  how="You will discretize the continuous equation three ways in code, plot the resulting memory kernels, and learn to read a model's memory horizon straight off its decay parameters."
:::

### 2.1 The equation and the cast of characters

A continuous linear state space model reads:

```text
h'(t) = A·h(t) + B·x(t)        (state evolution)
y(t)  = C·h(t)                 (readout)
```

Three matrices, one story. **A** decides how the state persists — negative eigenvalues
mean the state relaxes toward zero, like a spring damper. **B** decides how much of the
current input enters the state. **C** decides what part of the state becomes output. A
fourth term, a direct skip `D·x(t)`, lets the output see the input without passing
through memory — production models include it because it is nearly free and
empirically helpful.

The state h is the model's memory. Its dimension (d_state or N in the papers) is how
many independent quantities the model can track at once. If you remember exactly one
thing about SSMs before Chapter 3, make it this: *the state is a compressed, evolving
summary, and every architectural choice in this book is a choice about how that summary
is written, kept, and read.*

### 2.2 Discretization: three ways to cross a step

Tokens arrive at discrete steps; the equation lives in continuous time. Discretization
integrates across each step of size Δ, and *how* you integrate is a real design decision.
Exponential-Euler — the workhorse inside Mamba-1/2 — assumes the write happens at the end
of the step: `h_t = α·h_{t−1} + Δ·b·x_t` with `α = e^{aΔ}`. Zero-order hold solves the
integral exactly for an input held constant across the step, replacing the write weight
with `(e^{aΔ} − 1)/a`. The exponential-trapezoidal rule — Mamba-3's upgrade — blends the
writes from both ends of the step through a learned gate, and Chapter 6 gives it a full
chapter of its due.

![The three discretization rules produce different impulse-response kernels from the same continuous system.](images/fig-discretization.png)

The MambaLab **Discretization Studio** makes all three tangible: set a decay rate and a
step size, then watch the coarse discretization track or miss the fine reference. Two
numbers to take away from playing with it: per-step decay α = e^{aΔ} is the model's
memory-per-step, and the number of steps until a token's influence halves is
ln(2)/(aΔ) — the memory horizon you can read straight off any SSM's initialization.

:::lab{id="m2-trap-1" title="The Unit-Step Trap"}
**Named trap:** comparing two SSM checkpoints by their decay α without checking Δ.

**Reproduce:** model A has α = 0.99 per step; model B has α = 0.98 per step. Ask which
remembers longer and the class says A. Then reveal A runs at Δ = 1.0 and B at Δ = 0.25:
B's per-unit-time decay is e^{a·0.25} per quarter-step — a *longer* real-time memory.

**Corrective derivation:** the physical decay rate is a = ln(α)/Δ. Comparisons require
equalizing on a, not α; two checkpoints are comparable only in (a, Δ) pairs, or in
half-lives expressed in the same units.

**Self-check:** why do the papers report dt ranges ([0.001, 0.1]) rather than α ranges?
(Answer in the Workbook, Chapter 2 key.)
:::

### 2.3 From S4 to S4D: the structured kernel lineage

Naive SSMs were known for decades but untrainable at scale — a dense A matrix is both
slow to exponentiate and hostile to gradients through long products. S4's breakthrough
was structure: constraining A (originally to a HiPPO-inspired form that provably
compresses history into polynomial memory, then, in the S4D simplification, to *diagonal*) so
the recurrence decomposes into independent one-dimensional channels. Diagonal A turns
every operation of the previous paragraph into elementwise arithmetic, and the kernel
into a sum of decaying complex exponentials — trainable, fast, and expressive enough to
win long-range-accuracy benchmarks that had humbled Transformers.

This is the lineage Mamba inherits and then *deliberately walks away from*: S4 channels
are input-independent — the same kernel processes every token — which Chapter 4's
selectivity argues is precisely what language cannot tolerate. But the S4 legacy remains
load-bearing: the dt initialization ranges, the stability discipline around decay
parameters, and the whole "read the memory horizon off the parameters" habit.

:::rigor{level=deep}
Why HiPPO matters in one paragraph: HiPPO (High-order Polynomial Projection Operators)
derives the A matrix whose linear ODE projects input history onto polynomial bases —
the leading operator, HiPPO-LegS, keeps *all* timescales simultaneously and provably
compresses the past with memory that scales like O(1) state for O(L) history. S4's
original A was a discretized LegS matrix; S4D's diagonal approximation replaced it with
independent complex decays that approximate the same multi-timescale behavior. When
Mamba papers speak of "timescale initialization," they are speaking this dialect —
log-uniform dt spreads channels across exponentially spaced half-lives.
:::

![A cartoon: a very literal model tries to remember a whole novel by keeping every page in its arms.](images/comic-forgetful.png)

### 2.4 What the state buys and what it costs

With a fixed-size state, memory cost is O(1) per generated token — the KV-cache algebra
of Chapter 1 collapses to a few kilobytes per layer. The computation per token is O(N)
state updates — linear, and trivially parallel across channels. The bill arrives at
*expressiveness*: a fixed budget of real numbers must summarize everything the model
decided to keep, and two failure modes define the family's frontier. **Interference** —
items written to the same channels corrupt each other (the toy model in Chapter 6 hits
this literally). **Exactness** — a needle buried 300,000 tokens back either survived
compression or did not, and no query at the end can revive what the state overwrote.

Those two costs are the honest price of everything good in this book, and the rest of
the family's history is a negotiation with them: selectivity (Chapter 4) decides *what*
deserves the state; structured duality (Chapter 5) makes training it tractable;
Mamba-3's pillars (Chapter 6) raise the quality per byte of state; hybrids (Chapter 8)
rent attention's exactness back in small doses. Keep score of the negotiation as you
read — it is the real skill this book transfers.

## Chapter 3 — The Duality Principle

:::fourq
  what="The exact equivalence between an SSM's recurrence view (step through tokens) and its convolution view (apply the impulse-response kernel) for linear time-invariant parameters."
  why="Because it is the bridge between two worlds: recurrence gives O(L) inference with a fixed state, convolution gives parallelism for training. Every efficient SSM — from S4's kernel convolutions to Mamba's scans to SSD's matmuls — is one of these two views scheduled cleverly."
  when="Both views apply whenever parameters are constant across the sequence. Selectivity (Chapter 4) breaks the convolution side — knowing exactly *which part* breaks is what lets you reason about what Mamba gives up."
  how="You will compute both views in MambaLab's Duality Lab, watch them agree to float64 epsilon, and then time them to see why 'better complexity' and 'faster wall-clock' are different claims."
:::

### 3.1 Unrolling a recurrence gives a kernel

Take the LTI recurrence `h_t = α·h_{t−1} + w_t` (w_t = Δ·b·x_t) and unroll it. The state
after t steps is a sum of every write so far, each multiplied by the product of every
decay that happened after it: `h_t = Σ_{s≤t} α^{t−s}·w_s`. Substitute the readout and
the output is `y_t = c·Σ_s α^{t−s}·w_s` — every output is a fixed weighted sum of past
inputs where the weight depends only on *distance*, not position. A sum whose weights
depend only on `t − s` is, by definition, a convolution with kernel
`k_j = c·α^j·Δb`.

The kernel has a physical meaning: feed the model a unit impulse and record the state's
response — that recorded trace *is* `k`. S4-style models are built around this picture:
design the kernel (long, multi-scale decays), then compute outputs as convolutions,
parallel over the whole sequence. The catch is cost: materializing all L² pairs is
O(L²), which motivated S4's split into a parallel FFT convolution at training and the
O(L) recurrence at inference — the first appearance of the two-views pattern.

### 3.2 Two views, one output — exactly

The MambaLab Duality Lab runs three computations on the same signal and parameters: the
sequential scan, the naive convolution, and an associative prefix scan. The readout
reports the maximum disagreement, and it never leaves 1e-12 territory: the views are not
approximations of each other, they are the same sum in different orders. Float64 agrees
because the orders differ only in *rounding*, not in mathematics.

![The recurrence view and the convolution view produce identical outputs — the Duality Lab renders all three curves overlapped.](images/fig-duality.png)

The prefix scan deserves a moment of its own. The pair-combine
`(α₂, w₂)∘(α₁, w₁) = (α₂α₁, α₂w₁ + w₂)` is associative, and any associative operation
admits a parallel prefix algorithm with O(log L) depth. This is the algebraic fact that
killed the "recurrence cannot parallelize" objection from Chapter 1 — and it generalizes
from scalars to the matrices and outer products of real models, which is exactly what
production scan kernels do.

:::keyconcept
  title="Duality is a scheduling freedom, not an approximation"
When parameters are LTI you may schedule the same model as a recurrence (sequential,
O(L), fixed memory) or a convolution (parallel, O(L²) work, tensor-core friendly) or a
prefix scan (parallel, O(log L) depth). Pick per hardware. The model's *quality* does not
depend on the choice — which is why chunk-size and kernel-implementation changes are
safe performance knobs.
:::

### 3.3 Where the equivalence breaks — precisely

The kernel argument needs weights that depend only on distance. The moment Δ, B, or C
becomes a function of the current token, the weight of input s in output t is a *path
product* `Π_{r=s+1..t} α_r` — different for every (s, t) pair, not a function of t−s.
There is no kernel anymore; averaging the per-step kernels into one is the trap we name
in Part 2's Pitfall Lab, and it is not a small error: the map from α-sequences to
kernels is nonlinear, so no average recovers the family.

This boundary is worth internalizing as a rule of thumb: **selectivity costs the
convolution view and keeps the scan view.** After Chapter 4, Mamba-1's world is
scan-only for training — until Chapter 5's SSD restores a matmul-shaped parallelism for
a restricted but important class. The dance between "how much structure can we keep
while making parameters input-dependent" is the technical story of 2023–2026 in one
sentence.

### 3.4 Timing is believing (carefully)

Run the Duality Lab's timing table at L = 32 and again at L = 1024. Below a few hundred
tokens, the "quadratic" convolution often wins on a CPU because all its work is
independent; past a few thousand, the linear scan pulls away. Neither result generalizes
directly to GPUs — different memory hierarchy, different parallelism budget — but the
*shape* of the lesson generalizes completely: asymptotics describe how cost grows, not
which implementation is faster at your length. Keep the habit of asking "measured where,
by whom, at what length?" every time a complexity claim does duty for a performance
claim. The same skepticism, applied to published benchmark tables, is Chapter 7's
subject.

## Chapter 4 — Mamba: Selectivity

:::fourq
  what="Mamba (Gu & Dao, 2023) makes the SSM's step size Δ and input/output matrices B, C functions of the current token — 'selective' state space models (S6) — inside a block with SiLU gating and a short causal convolution (dropped in Mamba-3)."
  why="Language is not a smooth signal: one token (a negation, a quote-open) can change the meaning of everything after it, and a time-invariant kernel treats all tokens identically. Selectivity gives the model a learned, content-aware policy for what to write, keep, and read."
  when="This is the default for language in the Mamba family. It costs the convolution view (Chapter 3), which is why Mamba-1's training needed a custom parallel scan — the hardware-aware algorithm that made the whole thing practical."
  how="You will drive the Selectivity Playground, ablate selectivity to watch memory smear, and work the write/forget trade algebra until Δ feels like a real engineering dial."
:::

### 4.1 The policy, not the pulse

Every token now gets its own Δ_t, B_t, C_t, projected from the token's embedding:
softplus keeps Δ positive, and clamping into [dt_min, dt_max] — with dt_bias initialized
log-uniformly across that range — seeds the model with channels spanning exponentially
many memory horizons (the S4D inheritance). The per-step decay is α_t = e^{a·Δ_t}, so a
large Δ writes strongly *and* forgets fast; a small Δ writes weakly and persists. The
model can now spend state on "4 2 7" and flush "the code is" — the same input stream,
two different retention policies, token by token.

![Per-token step sizes and the resulting state trajectory under a selective policy — digits persist, punctuation flashes over.](images/fig-selectivity.png)

The Selectivity Playground turns this into a felt experience: its glass-box policy
assigns small Δ to digits, large Δ to punctuation, and its ablation slider collapses
everyone to the mean. At 100% ablation the state smears — punctuation dents it
permanently — which is exactly the fixed-Δ world of Chapter 2. The gap between those two
states is what selectivity buys.

### 4.2 The write/forget trade, algebraically

The weight of a token written at step s on the state at step T is
`Δ_s · Π_{r=s+1..T} α_r`. Both factors move with Δ: raising Δ anywhere raises writes
nearby and decays everything after. For any channel read at horizon H, the useful Δ
scales like 1/H — which is why the init range's upper bound sits at 0.1, not 4, and why
"just increase Δ to learn more" ends in the amnesia of Part 3's Pitfall Lab. The trade
is not a bug to tune away; it is the budget of a fixed-size state made visible.

The other two projections matter as much as Δ. B_t decides *what enters* — with
selectivity, a key token can write a binding into the state while filler writes nearly
nothing. C_t decides *what the output reads* — the read is now content-addressed, which
in the toy models of Chapter 6 literally implements associative recall. One projection
 trio, three jobs: retention rate, input gate, read key.

### 4.3 The block and the hardware-aware scan

Around the selective SSM sits a Transformer-shaped block: pre-norm residual, fused input
projection producing z (gate) and x (values) plus the SSM parameters, the SSM body, then
`out_proj(y ⊙ SiLU(z))`. The gate lets the output modulate itself token-wise — cheap and
consistently helpful. Mamba-1/2 also include a short causal conv1d (width 4) before the
SSM: local token mixing that lets a token's parameters depend on its immediate context —
remember this when Mamba-3 drops it in Chapter 6.

The engineering contribution that made Mamba practical was the **selective scan**: a
GPU kernel that computes the (now input-dependent) recurrence in fused, memory-optimal
fashion, exploiting the fact that the state is small relative to activations so it
lives in fast SRAM while the sequence streams through. The lesson generalizes beyond
this model: when a recurrence is unavoidable, the fix is not "invent parallelism" but
"move the right data to the right memory" — Chapter 6's hardware section develops this
into a worldview.

:::rigor{level=standard}
Capacity intuition for why one SSM layer is not a total memory: the state is N real
numbers per channel-set; N = 16 (d_state 16) holds perhaps N distinct key-value bindings
reliably before interference. This is why associative-recall benchmarks punish small
d_state and why Mamba-3's headline "quality of d_state 128 at the cost of d_state 64"
(Chapter 6) is a statement about the *write/read* machinery, not just size.
:::

:::lab{id="m4-trap-1" title="The Bigger-Δ Trap"}
**Named trap:** raising Δ globally to "make the model learn faster."

**Reproduce:** in the Selectivity Playground, set the store class's rate to 4.0. Digits
write hard and vanish within two tokens; the state plot flatlines. The model is now a
notably expensive high-pass filter.

**Corrective derivation:** retained weight = Δ_s·e^{−a·Σ_{r>s}Δ_r}. For horizon H, the
decay exponent grows like a·Δ·(H − s): any Δ above ~1/H bleeds memory faster than the
write pays. Optimal per-channel Δ tracks its read horizon — which is why a
log-uniform init across an *exponentially wide* range, not a uniform one, is the
standard.

**Self-check:** a telemetry model must hold features for 10,000 steps. Estimate the Δ
range you would initialize. (Workbook Chapter 4 key walks it.)
:::

## Chapter 5 — Mamba-2 and State Space Duality

:::fourq
  what="State Space Duality (SSD, Dao & Gu 2024): for scalar-times-identity decays, an SSM is exactly a masked attention-like matmul over a semiseparable (decayed lower-triangular) matrix — enabling a chunked, tensor-core training algorithm."
  why="Because selectivity broke the convolution view and left Mamba-1 with scan-only training; SSD restores matmul-shaped parallelism — the difference between 'runs' and 'scales' for the architecture."
  when="The scalar-A restriction is the price of admission (per-head scalar decays instead of full diagonal matrices); chunking sizes then become a pure performance knob with provably identical outputs."
  how="You will draw the semiseparable mask in the SSD Chunk Visualizer, verify chunk-size invariance numerically, and learn the chunk algorithm well enough to read its production kernels."
:::

### 5.1 The restriction that buys a matrix

Mamba-2 restricts each head's A to *scalar × identity*: every state channel of a head
decays with the same α_t (t from the token, as before). Unrolling the now-shared decay,
the output matrix Y is the input writes W masked by a lower-triangular matrix whose
(t, s) entry is the path product `Π_{r=s+1..t} α_r`. That matrix is **semiseparable**:
lower-triangular, and each of its rows differs from the previous by a simple scaling —
which makes it storable in O(L) parameters instead of O(L²) entries. Semiseparable
matrices are the exact object "linear-recurrence history compression" compiles to.

The punchline that names the paper: attention computes
`Y = softmax(QK^T/√d)·V` masked causally; SSD computes
`Y = (L ∘ C·B^T)·X` masked causally — the *same shape*, with the decay matrix L
replacing softmax. The difference between the two is a normalization choice: softmax
renormalizes rows after masking; SSD's mask entries are decay products. Two
architectural dynasties that looked opposed are, on this view, one family with
different mask functions.

![The chunked SSD computation mask — intra-chunk causal bands computed by matmuls, cross-chunk states passed sequentially.](images/fig-ssd-mask.png)

### 5.2 The chunked algorithm

Cut the sequence into chunks of C. Inside a chunk, all contributions form the diagonal
block of L — one masked matmul (with the decay matrix materialized from log-space prefix
sums of α). Across chunks, only each chunk's *final state* flows to the next — a
sequential handoff of O(L/C) small states. Total: matmul-dominated compute with a
negligible sequential spine, tensor-core occupancy as the only real tuning axis. This is
the algorithm that made Mamba-2 training throughput competitive with Transformers on the
hardware of the day, and it survives into Mamba-3 with an extra band (Chapter 6).

The implementation discipline around chunked code is worth copying wherever you do
numeric engineering: a **sequential reference** (Part 1's `sequentialScanVec`) and an
**invariance assertion** (outputs identical for chunk sizes 1, 3, 4, 7, 16, 64, to
1e-12). The reference is trivial to write and trust; the assertion catches the entire
class of blocked-implementation bugs — wrong transposes, off-by-one chunk boundaries,
double-counted boundaries — before they can masquerade as quality regressions.

:::keyconcept
  title="Chunk size is a performance knob, not a modeling choice"
Outputs are invariant to chunk size by construction. Tune C for occupancy and memory:
larger C amortizes more matmul per handoff but grows the intra-chunk activation memory
by C×. The papers' typical C = 64–256 reflects hardware, not theory.
:::

:::lab{id="m5-trap-1" title="The Shape-Swap Trap"}
**Named trap:** flipping one index when transcribing the intra-chunk einsums — the
D (memory) and P (content) axes quietly swap roles.

**Reproduce:** worksheet L4 has you write all four einsums by hand, then check them
against `chunkedScan`'s actual operations. The "simplified" version broadcasts instead
of contracting — and if you remove the reference test, the model still trains, just
slightly worse, which is the most expensive kind of bug to find.

**Corrective derivation:** write every term with named indices (t, s for positions; p
for content; d for memory; h for heads). The state is (P, D): writes contract over d,
reads contract over d, decay contracts over neither. Any formula that cannot name an
index is not yet a formula.

**Self-check:** why is the decay matrix computed from *log* prefix sums? (Underflow:
products of hundreds of α's vanish in float64; differences of logs survive. Workbook
key explains the clamp.)
:::

### 5.3 What SSD does not cover — and why that matters

The scalar-A restriction gives up the per-channel decays of S4D: one decay per head per
step instead of one per channel. The SSD paper's argument is empirical: with selective,
data-dependent decays and gating, the expressiveness lost to scalar A is recovered
several times over by scale and by the matmul-shaped training. Mamba-3 keeps the
restriction and builds its three pillars on top — which tells you the community judged
the trade worth keeping. When you evaluate any "structured SSM" claim, find this axis
first: *what is the decay parameterization, and what did the authors trade for their
training algorithm?*

## Chapter 6 — Mamba-3: The Inference-First Redesign

:::fourq
  what="Mamba-3 (Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu — arXiv:2603.15569, ICLR 2026): a selective SSM redesigned around decode-time economics, with three headline mechanisms — exponential-trapezoidal discretization, complex-valued state via cumulative rotation (the RoPE trick), and MIMO rank-R writes — plus BCNorm, data-dependent A, and the removal of the conv1d."
  why="Because it is the clearest public example of architecture co-designed with the hardware it runs on: every pillar either raises decode arithmetic intensity, removes a kernel launch, or stabilizes training at scale. Reading it well teaches a transferable design method, not just a model."
  when="Mamba-3-shaped blocks are the current quality-per-byte frontier of the family. Kernel and checkpoint maturity (Chapter 8's caveats) decide when you actually deploy one; the concepts are worth learning now regardless."
  how="Each pillar gets its own MambaLab tab and its own section here: slide the trapezoid gate, spin the phase wheel, count the decode MACs — then read the composition diagram until you can rebuild it from memory."
:::

### 6.1 The inference-first worldview

Mamba-2 optimized *training* — the SSD chunked matmuls above. Mamba-3's authors observed
that for deployed models the economics often flip: autoregressive decoding is
memory-bandwidth bound, meaning the GPU spends most of its time moving the state tensor
through HBM and its compute units idle. Under that regime, the rational design goal is
not fewer FLOPs but **more useful FLOPs per byte moved** — and, wherever possible,
fewer bytes. Mamba-3 is that optimization, applied three times. Keep the lens in mind
as each pillar lands; the pattern (spend what is idle, save what is scarce) is the
transferable part.

Paper-reported results to anchor the story (theirs, at their scale, cited as such):
Mamba-3 (MIMO) outperformed parameter-matched Transformers by 2.2 points, Mamba-2 by 1.9,
and Gated DeltaNet by 1.8 on average downstream benchmarks at 1.5B parameters trained on
~100B tokens; and Mamba-3 at d_state 64 matched Mamba-2 at d_state 128 — half the
decode state at equal quality. It also near-solved synthetic arithmetic and
state-tracking tasks where Mamba-2 sat at chance. Chapter 7 teaches you to read such
lists with respect and skepticism in equal measure.

### 6.2 Pillar one: the exponential-trapezoidal rule

Euler discretization weights only the current write — a first-order approximation whose
error at large steps is exactly the part of the integral you ignored. Mamba-3 blends
both ends of the step through a learned gate λ_t:
`h_t = α·h_{t−1} + β·(bx)_{t−1} + γ·(bx)_t` with `α = e^{ΔA}`, `β = (1−λ)·Δ·α`,
`γ = λ·Δ`. At λ = ½ the rule is second-order accurate — the same Δ, dramatically less
error — and the Discretization Studio from Chapter 2 already showed you the mechanism
with the λ slider.

The systems consequences are the interesting part. The write now straddles two tokens,
so the state transition itself performs local mixing: the standalone conv1d of
Mamba-1/2 — whose entire job was local mixing — is **removed**, taking with it one
kernel launch, a conv-state buffer in every streaming pipeline, and a family of
variable-length padding edge cases. The inference cache grows instead by `bx_prev` (the
previous write) and the running angle (next pillar) — state you now must carry because
the recurrence is genuinely second-order in the writes. Training survives: in matrix
form, the trapezoid composes SSD's decay mask with a two-band matrix, so the chunked
matmul story holds.

:::keyconcept
  title="Higher-order discretization as a systems trade"
What Mamba-3 bought with the trapezoid: numerical accuracy at large steps, a second
local-mixing window, and one fewer layer to schedule. What it paid: a fatter cache
(state + bx_prev + angle) and a slightly hairier chunked algorithm. Neither side is
free; the paper's argument is that the exchange rate favors the trapezoid at
production step sizes.
:::

### 6.3 Pillar two: complex state via the RoPE trick

A real, monotone state scales up or down; it cannot rotate, so it cannot represent
cycles — parity, modular arithmetic, anything periodic. Mamba-3 gives the state phase:
channel *pairs* evolve under `h ← α·R(θ)·h + w` with a data-dependent cumulative angle
Θ_t = Σ θ_s. Implemented naively that is complex arithmetic in GPU kernels — awkward.
The trick the paper proves and MambaLab demonstrates numerically: absorb the rotation
into the projections. Rotating B_s by −Θ_s and C_t by −Θ_t *before* a plain real scan
is algebraically identical — the cumulative phase collapses into a relative phase
Θ_t − Θ_s between read and write, exactly the structure RoPE brings to attention.

The parity result follows almost trivially once phase exists: let each 1-bit advance
Θ by π. Then cos(Θ_t) = (−1)^{count} — the running parity, sitting in the state in a
single coordinate. Our toy trainer (Chapter 7) turns this into a measured fact:
the euler-flavored model pins at 50% (chance, *provably* out of a linear readout's
reach), the rotary-flavored model reaches 100% after escaping a flat initialization
saddle. The curve of that escape — chance for thousands of steps, then sudden
perfection — is one of the most instructive plots in this book, and it is generated by
the trainer you can run yourself.

:::rigor{level=deep}
Why the phase trick is "RoPE" and not merely "like RoPE": for complex vectors the
readout y_t = Re(conj(c_t)·h_t) with h_t = Σ_s (Π_{r>s} α_r)·e^{i(Θ_t − Θ_s)}·w_s
factors as h_t = e^{iΘ_t}·ĝ_t with ĝ_t = Σ_s (Π α)·e^{−iΘ_s}·w_s. Therefore
y_t = Re(conj(e^{−iΘ_t}c_t)·ĝ_t) — i.e., the *identical* value is produced by rotating
the write and read vectors by the cumulative angle and running a purely real scan.
`rotaryTrickScan` and `complexPairScan` in the Mamba-3 Mechanics tab are these two
computations, agreeing to 1e-10.
:::

### 6.4 Pillar three: MIMO — arithmetic intensity by design

Decode's bottleneck is bytes, not FLOPs: each token must read the state from HBM, no
matter how little math you do with it. Mamba-2's SISO write — a rank-1 outer product —
uses the bytes once and idles the tensor cores. Mamba-3's MIMO formulation projects into
a rank-R space (R = 4 default) and performs a rank-R write/read through the *same*
P×D state: `Bx = Σ_r x_r ⊗ B_r`, with per-rank gates and a rank-reducing output
projection. The state bytes are unchanged; the MACs per token multiply by R. On the
hardware lottery's terms: turn idle compute into accuracy, keep the memory bill flat.

![Decode arithmetic intensity: SISO versus MIMO rank-R on the same state bytes.](images/fig-mimo.png)

Measure it yourself in the Mechanics tab — the MAC counter and a browser micro-timing
sit side by side, with the caveat that a JS loop is a toy stand-in for a real kernel and
is labeled as such. The *claim structure* is the lesson: the paper does not say "MIMO is
4× faster"; it says MIMO performs up to 4× the FLOPs **at unchanged wall-clock**, and
your serving stack's saturation point decides what you actually get (Chapter 8 returns
to the batch-size crossover where even that stops being free).

### 6.5 The block, assembled

The full Mamba-3 mixer, in the order the code applies it: RMSNorm → one fused in-projection
producing z, x, B, C, and the per-token scalars (dt, A, λ, angle) → BCNorm (per-group
RMS normalization of B and C with learnable biases — the QK-Norm analogue, added because
A is now data-dependent too and every write-path magnitude needs taming) → cumulative
angle from the angle projection scaled by dt → rotate B and C by Θ → the trapezoid scan
(rank-R writes) → read with rotated C plus a per-head D skip → SiLU(z) gating → out-projection.
A learnable `trap` gate sigmoid keeps λ in (0,1); A is projected from the input and
floored (−A_floor) for stability; the conv1d is absent — its two jobs are now done by
the trapezoid window and the depth of the stack.

![The three pillars of Mamba-3 around the state cell — trapezoid, rotation, MIMO.](images/fig-mamba3-pillars.png)

:::lab{id="m6-trap-1" title="The Cache-Amnesia Trap"}
**Named trap:** serving Mamba-3 with a Mamba-2-shaped cache.

**Reproduce:** run the sequential recurrence at λ = 0.7 on a pulse train, once carrying
`bx_prev` and once zeroing it. The outputs diverge within two tokens, and the error
grows with λ — the gate you celebrated as "more accurate" is now a state you forgot to
allocate.

**Corrective derivation:** the trapezoid recurrence is second-order in writes:
`h_t = α_t h_{t−1} + β_t (bx)_{t−1} + γ_t (bx)_t`. Nothing in h_{t−1} stores (bx)_{t−1};
the state space of the recurrence is (h, bx_prev, Θ). Production caches match: the
community JAX implementation's Mamba3Cache carries angle_states, ssm_states, k_states,
v_states; the official Mamba-3 cache carries the same fields under other names.

**Self-check:** which pillar shrank the cache? (conv1d removal — no conv state.)
:::

## Chapter 7 — Training, Initialization, and Honest Evaluation

:::fourq
  what="The recipes that make Mamba-family models train (dt bias init, A flooring, BCNorm, optimizer choices) and the discipline that keeps evaluation claims honest (scope, baselines, kernel context)."
  why="Because the distance between 'the paper's number' and 'my model's behavior' is almost always a recipe or a scope mismatch — and because evaluation gullibility is expensive in exactly the places money is."
  when="Every time you train, fine-tune, or read a benchmark table. The recipes transfer to any decay-based model; the evaluation discipline transfers to everything."
  how="You will run the toy trainer end to end, watch a real saddle escape, and complete a caveats checklist that turns any benchmark table into a set of questions."
:::

### 7.1 Initialization is memory design

The recipes here read like flavor text and are load-bearing. **dt_bias**: initialized via
inverse-softplus so dt starts log-uniform across [0.001, 0.1] — channels begin spanning
exponentially many horizons (Chapter 4's design intent, baked in at step zero).
**A**: kept negative and floored away from zero (Mamba-3: projected, activated, clamped
at −1e-4) so no channel spontaneously becomes an integrator that overflows. **D skip**:
initialized to one so early training passes the input through while the state warms up.
**BCNorm + biases**: B and C normalized per group with learnable scale — stabilization
that matters more as the write path grows more data-dependent. None of these are
hyperparameters you should invent from scratch on a new project; they are the family's
accumulated scar tissue.

![Training accuracy curves from the shipped toy trainer — note the parity-rotary saddle escape near step 4500.](images/fig-parity.png)

The figure above plots the shipped trainer's curves (seed 7, P = 8, D = 8 — illustrative
modeling, tiny scale). Two stories live in it. The recall pair: both flavors reach 1.00 —
an outer-product state is a linear-attention memory, and recall is what that memory is
*for*. The parity pair: euler-flavored pins at 0.50 for all 6,000 steps (loss glued to
ln 2 — the model is not slow, it is *impossible*), while rotary-flavored sits at chance
for ~4,500 steps and then escapes to 1.00. That saddle escape is why the trainer
documents its phase-scale initialization: at θ ≈ 0 parity is invisible and gradients
vanish; the init gives the phase pathway signal to climb. We verified the failure mode
too — with a near-zero init, rotary parity fails exactly like euler. Initialization as
memory design, demonstrated end to end.

### 7.2 The recipe checklist (what production code does)

Consolidating the family's training stack as of the Mamba-3 papers: pre-norm residual
blocks with RMSNorm; fused input projections; Adam with β₂ ≈ 0.95–0.999 (the papers'
large runs use 0.95; our toy uses 0.999 happily at small scale); dt clamp range
[0.001, 0.1] with log-uniform bias init; A flooring; BCNorm; tied embeddings; no
weight decay on decay/gate parameters; gradient clipping near 1.0. For chunked training:
chunk size 64–256 chosen for occupancy, with the invariant reference always in the test
suite. The Workbook's L5 lab walks this checklist against the toy trainer so you see
each line's *effect*, not just its existence.

### 7.3 Reading benchmark tables without losing your money

The Mamba-3 claims in Chapter 6 are honest claims — and every one of them has a scope
you must carry with you. The 1.5B comparison point: parameter-matched models on ~100B
FineWeb-Edu tokens, general English language modeling — *not* post-trained math or code
aggression, *not* multilingual, *not* your domain. The retrieval caveat: in follow-up
exact-extraction evaluations (the paper discusses SWDE/FDA-style settings at
short-to-moderate contexts), pure SSMs still trail full attention — the fixed state
ceiling of Chapter 2, measured. The speed caveat: "up to 4× FLOPs at unchanged
wall-clock" holds below the decode saturation point; at very large batch, compute
ceiling arrives and MIMO's extra FLOPs become visible. None of these caveats soften the
result; each one just tells you *where the result lives*.

:::keyconcept
  title="The five questions to ask any architecture benchmark"
(1) Matched on what — parameters, FLOPs, tokens, data? (2) Measured on what task family,
and does my workload live there? (3) Which kernel generation — is the implementation as
mature as the baseline's? (4) At what batch/hardware does the efficiency claim hold?
(5) What task family does the architecture *admit* it cannot do (for Mamba-3: exact
extraction at unbounded depth)? A table that cannot answer these is not evidence; it is
advertising.
:::

:::lab{id="m7-trap-1" title="The Linear-Means-Faster Trap"}
**Named trap:** quoting O(L) complexity as a latency promise.

**Reproduce:** the Duality Lab timing table at L = 32: the O(L²) convolution beats the
O(L) scan on a CPU. At L = 4096 on a GPU with an unoptimized scan, attention kernels can
still win — kernel maturity is a real variable, and the hardware lottery (Chapter 8) is
the named phenomenon.

**Corrective derivation:** wall-clock ≈ work / throughput + stalls. Complexity bounds
*work*. Throughput and stalls (memory movement, launch overhead, synchronization) differ
by orders of magnitude across operations and hardware generations. A complexity claim
transfers across scales; a speed claim transfers across nothing.

**Self-check:** which Mamba-3 pillar is *deliberately* higher-work? (MIMO — more FLOPs
per byte, hidden under memory latency. The anti-example that proves the rule.)
:::

## Chapter 8 — Hybrids, Deployment, and the Frontier

:::fourq
  what="The production pattern of interleaving a small fraction of full-attention layers into SSM stacks (Jamba, IBM Granite 4.0, NVIDIA Nemotron-H — typically 6:1 to 9:1 SSM:attention), plus the deployment discipline (kernel maturity, KV budgets, retrieval strategy) and the open frontier (hardware co-design, agentic memory, byte-level modeling)."
  why="Because pure anything loses at the edges: fixed states cap exact retrieval, pure attention caps streaming economics. The industry's answer — the hybrid ratio — is the most consequential architecture decision you will actually make."
  when="Whenever a workload mixes streaming volume with occasional exact lookup — which is to say, most real workloads."
  how="You will build the decision framework (workload → layer mix → serving checks), tour the named model families with their cited patterns, and leave with a 30/60/90-day adoption plan in the Student Guide."
:::

### 8.1 The hybrid ratio, and why it works

A fixed-size state cannot guarantee exact needle-in-a-haystack retrieval over arbitrary
depths — Chapter 2's ceiling, and Mamba-3's authors say so themselves. But workloads
that need exactness usually need it *occasionally*, not every token. Interleave one
full-attention layer for every 6–9 SSM layers: the stack streams at recurrent economics
93% of the time, and the sparse attention layers give exact lookup at a fraction of the
KV-cache growth of a full stack. Ratios near 5:1 also appear in hybrid analyses; the
right number is a function of retrieval intensity and latency SLA, not a universal
constant — treat "the" ratio as a starting grid search, not a law.

The named families give the pattern production cover. AI21's Jamba combines Transformer
and Mamba layers with mixture-of-experts; IBM Granite 4.0 pairs Mamba-2-style layers with
attention and positions itself on inference economics; NVIDIA's Nemotron-H explores
hybrid stacks for efficiency. The 2027-era editorial narrative this course ships with
puts it plainly: the question is no longer *whether* recurrence can work beside
attention, but *how much attention a model actually needs, and where in the stack it is
worth its cost.*

:::keyconcept
  title="Layer placement is a serving decision"
Where the attention layers sit changes p99 time-to-first-token (they gate prefill depth),
VRAM ceiling (KV growth per attention layer), and retrieval fidelity. Budget them like
infrastructure, because they are: KV budget, TTFT target, and extraction-accuracy target
form one constraint triangle, and the hybrid ratio is its dial.
:::

### 8.2 The deployment caveats checklist

Before any Mamba-family model carries production traffic, walk this list — each item is
a real incident class from the field:

1. **Kernel maturity**: is there a fused, tested kernel for *your* shapes, dtype, and
   hardware? Community implementations vary (our research flagged two that deviate from
   the official cache shapes — check before you trust a checkpoint loader).
2. **Normalization placement**: BCNorm pre- versus post-gate changes gradient flow;
   grouped versus per-head norms change variance calibration under bf16/fp8. Re-validate
   norm placement when porting; do not assume recipes port.
3. **Chunk-size × rank coupling** in chunked training: naive rank growth multiplies
   compute; the papers couple rank with chunking choices. Keep the invariant reference
   test green through any such change.
4. **Batch-size crossover**: above the decode saturation point, MIMO's FLOPs stop being
   hidden — measure at *your* batch mix.
5. **Extraction workload honesty**: semi-structured extraction (schemas, tables, JSON)
   still favors attention; route it to the hybrid's attention layers or to external
   retrieval, not to the SSM layers.
6. **Checkpoint ecosystem**: many teams prototype hybrids with established SSM
   checkpoints while tracking newer kernels — a legitimate staging strategy, not a
   compromise.

### 8.3 The frontier, briefly and honestly

Three directions carry the family's momentum. **Hardware–architecture co-design**: the
MIMO pattern (spend idle FLOPs, save scarce bytes) generalizes; expect more
decode-shaped optimizations, and expect edge deployment claims to require measurement
rather than faith — some SSM variants are now optimized *for* big GPUs, not small
devices. **Agentic memory**: an agent does not need every observation in its context
forever; the emerging pattern is a compact recurrent state for *working* memory plus
external stores (databases, retrieval) for *exact* memory — the architecture question
becoming a systems design question, which is where this book's readers live. **Byte-level
modeling**: tokenizers choke on code, names, and multilingual text; linear-time models
make byte sequences affordable — one of the more likely places for the family's next
quality jump. Each of these is a research bet, not a fact; hold them the way this book
taught you to hold benchmark tables.

### 8.4 Closing: what to build next

You now hold the complete chain: the wall (Ch1), the atom (Ch2), the scheduling freedom
(Ch3), the policy (Ch4), the training algorithm (Ch5), the inference-first redesign
(Ch6), the recipes and the skepticism (Ch7), and the production pattern (Ch8). The
Workbook's labs (L1–L8) turn each chapter into muscle memory; MambaLab's six tabs are
the simulators; and the tutorial series rebuilds all of it from an empty folder. When a
new paper arrives next quarter — and it will — read it with the five questions of
Chapter 7, place it on the map of Chapter 1's taxonomy, and ask the only question that
matters for your system: *which trade did it move?*

---

## Appendix A — The Math Cheat Sheet

```text
Discretization (per step, SISO channel):
  Euler      : h_t = α·h_{t−1} + Δ·b·x_t,           α = e^{aΔ}
  ZOH        : h_t = α·h_{t−1} + ((e^{aΔ}−1)/a)·b·x_t
  Trapezoid  : h_t = α·h_{t−1} + β·(bx)_{t−1} + γ·(bx)_t
               β = (1−λ)·Δ·α,  γ = λ·Δ,  λ = sigmoid(gate)
Selective (S6/Mamba-1..3): Δ_t, B_t, C_t (and Mamba-3's A_t) are token projections
SSD (scalar-A):  Y[t,s] = (Π_{s<r≤t} α_r)·C_t·B_s·x_s  — semiseparable mask
Chunked SSD: intra-chunk band = matmul; cross-chunk = final-state handoff
Mamba-3 rotation: h_t = α·R(Θ_t)·h_{t−1} + w,  Θ_t = Σ_{s≤t} <x_s, θ_proj>·Δ_s
  RoPE trick : rotate B_s by −Θ_s, C_t by −Θ_t → identical outputs, real arithmetic
MIMO rank-R  : Bx = Σ_r x_r ⊗ B_r  (same state bytes, ×R MACs)
Decode MACs  : SISO ≈ 4·N / token / layer;  MIMO ≈ 4·N·R
Memory horizon: half-life = ln(2)/(a·Δ) steps;  dt init log-uniform in [0.001, 0.1]
```

## Appendix B — Glossary

**Associative recall** — retrieving the value bound to a queried key from a stream; the
canonical small benchmark for state memories. **BCNorm** — Mamba-3's RMS normalization
of the B and C projections (the QK-Norm analogue). **BV cache / KV cache** — the stored
keys and values of past tokens in attention decoding. **Chunked SSD** — the
block-matmul training algorithm for scalar-A SSMs. **Duality** — the exact
recurrence/convolution equivalence for LTI parameters (and, broadly, the two-views
design pattern). **dt (Δ)** — the discretization step; controls write strength and
decay per token. **Exponential-trapezoidal rule** — Mamba-3's second-order
discretization blending adjacent writes via a learned gate λ. **Hardware lottery** —
the observation that architectures win partly by fitting the hardware ecosystem they
met. **Hybrid ratio** — SSM:attention layer interleaving (commonly 6:1–9:1). **MIMO /
SISO** — multi-input multi-output vs single, describing the rank of the state write
during decode. **RoPE trick** — absorbing cumulative phase rotation into B/C
projections, yielding complex-like state dynamics in real arithmetic. **Selective
SSM (S6)** — the input-dependent-parameter SSM at Mamba's core. **Semiseparable
matrix** — the decay-product lower-triangular matrix SSD equals. **State space model
(SSM)** — the recurrent atom h' = Ah + Bx, y = Ch.

## Appendix C — Sources and Further Reading

Verified sources, in reading order. Papers: Vaswani et al.,
*Attention Is All You Need* (arXiv:1706.03762, 2017). Gu, Goel, Ré, *Efficiently
Modeling Long Sequences with Structured State Spaces (S4)* (arXiv:2111.00396, 2021).
Gu, Gupta, Goel, Ré, *On the Parameterization and Initialization of Diagonal State
Space Models (S4D)* (arXiv:2206.11893, 2022). Gu & Dao, *Mamba: Linear-Time Sequence
Modeling with Selective State Spaces* (arXiv:2312.00752, 2023). Dao & Gu, *Transformers
are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space
Duality* (arXiv:2405.21060, 2024). Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu,
*Mamba-3: Improved Sequence Modeling using State Space Principles* (arXiv:2603.15569,
ICLR 2026). Lieber et al., *Jamba: A Hybrid Transformer-Mamba Language Model*
(arXiv:2403.19844, 2024).

Code repositories consulted for architecture ground truth (all FOSS; full attributions
in `THIRD_PARTY_NOTICES.md`): `state-spaces/mamba` and `state-spaces/s4` (official,
Apache-2.0); the Mamba-2 SSD experimental suite (Apache-2.0) whose verification style
inspired this book's test discipline; the community Mamba-3 implementations —
`mamba3-jax` (Apache-2.0, kernel-verified parity, the most complete reference for the
canonical flag surface), `mamba3-ssm` (MIT, training stack), and the single-file
clean-room PyTorch study (ideas cited; unlicensed code not reproduced); and the
InsideMamba lineage walkthrough. The editorial backbone — the hybrid families, the
deployment caveats, the frontier framing — follows the uploaded essay "AI's Next New
Thing Could Be an Old Idea: Why Recurrent Neural Networks Are Making a Comeback in
2027," quoted and paraphrased with attribution where its argument appears.
