/**
 * problemBank.ts — the JSON/CSV problem bank backing printable worksheets and
 * bank exports. Each problem: id, module, type, prompt, choices?, answer,
 * worked solution, difficulty. The bank doubles as the source for the workbook
 * self-checks (single source of truth, exported at build time too).
 */

export interface Problem {
  id: string
  module: string // m1..m8
  type: 'mcq' | 'numeric' | 'short' | 'diagram'
  prompt: string
  choices?: string[]
  answer: string
  solution: string
  difficulty: 1 | 2 | 3
}

export const PROBLEM_BANK: Problem[] = [
  {
    id: 'm1-q1',
    module: 'm1',
    type: 'mcq',
    prompt: 'Standard dense self-attention at sequence length n costs roughly…',
    choices: ['O(n)', 'O(n log n)', 'O(n²)', 'O(1)'],
    answer: 'O(n²)',
    solution:
      'Each of the n query tokens scores against n key tokens, so the score matrix alone has n² entries. Doubling context roughly quadruples attention compute (the KV cache grows linearly, but the attention computation is quadratic).',
    difficulty: 1,
  },
  {
    id: 'm1-q2',
    module: 'm1',
    type: 'short',
    prompt: 'Name the per-token memory that makes autoregressive Transformer decoding expensive at long context, and state how its size grows.',
    answer: 'The KV cache; it grows linearly with context length, and with batch size and depth.',
    solution:
      'During autoregressive decoding every past token contributes keys and values that must stay in memory. Cache bytes ≈ 2 × layers × heads × head_dim × context × bytes_per_element × batch. Linear-attention/SSM layers replace it with a fixed-size recurrent state.',
    difficulty: 2,
  },
  {
    id: 'm2-q1',
    module: 'm2',
    type: 'numeric',
    prompt: 'For a continuous decay rate a = −1 and step size Δ = 0.25, what is the per-step decay α = e^(aΔ)? (3 decimal places)',
    answer: '0.779',
    solution:
      'α = e^(−1 × 0.25) = e^(−0.25) ≈ 0.7788. Each step multiplies the state by 0.779 — the discrete memory half-life is ln(0.5)/ln(0.779) ≈ 2.8 steps.',
    difficulty: 1,
  },
  {
    id: 'm2-q2',
    module: 'm2',
    type: 'mcq',
    prompt: 'Zero-order hold (ZOH) discretization is EXACT for which input assumption?',
    choices: [
      'Input is band-limited',
      'Input is constant across each step',
      'Input is Gaussian',
      'Input is differentiable',
    ],
    answer: 'Input is constant across each step',
    solution:
      'ZOH integrates h\' = ah + bx exactly under the assumption that x is held constant over the interval, giving α = e^{aΔ} and write weight (e^{aΔ} − 1)/a. MambaLab\'s Discretization Studio demonstrates this with the constant-input check.',
    difficulty: 2,
  },
  {
    id: 'm3-q1',
    module: 'm3',
    type: 'short',
    prompt: 'What property must the parameters satisfy for the convolution view of an SSM to equal the recurrence view exactly — and which Mamba feature breaks it?',
    answer: 'Linearity and time-invariance (LTI): constant a, b, c, Δ. Selectivity (input-dependent Δ/B/C) breaks it.',
    solution:
      'A convolution is defined by a fixed kernel; that kernel only exists when the recurrence coefficients are the same at every step. Once Δ_t, B_t, C_t depend on the token, there is no static kernel — the scan view survives, the convolution view does not.',
    difficulty: 2,
  },
  {
    id: 'm3-q2',
    module: 'm3',
    type: 'numeric',
    prompt: 'A prefix (parallel) scan over L = 256 steps has span O(log L). How many combine stages is that (integer)?',
    answer: '8',
    solution: 'log₂(256) = 8 combine stages. Each stage is one associative merge pass — this is why scans can be scheduled as parallel matmul work on GPUs.',
    difficulty: 1,
  },
  {
    id: 'm4-q1',
    module: 'm4',
    type: 'mcq',
    prompt: 'In Mamba (S6), which parameters become functions of the input token?',
    choices: ['Only Δ', 'Only B and C', 'Δ, B, and C', 'None — selectivity is in the MLP'],
    answer: 'Δ, B, and C',
    solution:
      'All three are projected from the input (with A kept static per channel): Δ controls how fast the state decays and how much is written at each step; B controls what enters; C controls what is read. Mamba-3 goes further and makes A data-dependent too.',
    difficulty: 1,
  },
  {
    id: 'm4-q2',
    module: 'm4',
    type: 'short',
    prompt: 'Your selective model must both store digits for hundreds of steps AND flush punctuation immediately. Why can a single fixed Δ not do both, and what does selectivity change?',
    answer:
      'A fixed Δ forces one memory half-life for all tokens; selectivity gives each token its own Δ, so digits get small Δ (persist) while punctuation gets large Δ (overwrite).',
    solution:
      'The decay per step is α = e^{aΔ_t}; with one Δ the effective memory length is fixed for the whole stream — keeping digits means keeping noise. Input-dependent Δ makes the retention policy content-aware; the Selectivity Playground\'s ablation slider demonstrates the failure mode when this is collapsed.',
    difficulty: 2,
  },
  {
    id: 'm5-q1',
    module: 'm5',
    type: 'short',
    prompt: 'What is the semiseparable matrix structure that SSD equates to diagonal SSMs, and what does its causal mask look like inside one chunk?',
    answer:
      'A scalar-times-identity diagonal SSM equals attention against a lower-triangular matrix whose entries are decay products a^{t−s} — inside a chunk it is a causal (lower-triangular) band computed as one matmul.',
    solution:
      'h_t = α_t h_{t−1} + w_t unrolls to Y[t,s] = (Π_{s<r≤t} α_r)·w_s — the double product is exactly a lower-triangular decay mask. SSD\'s chunked algorithm computes the intra-chunk band with matmuls and passes only chunk-end states between chunks.',
    difficulty: 3,
  },
  {
    id: 'm5-q2',
    module: 'm5',
    type: 'mcq',
    prompt: 'Why does the chunked SSD algorithm keep outputs identical for any chunk size?',
    choices: [
      'It re-derives outputs from the same closed-form recurrence',
      'Chunk boundaries reset the state to zero',
      'It only changes memory layout, not math',
      'It uses higher precision at boundaries',
    ],
    answer: 'It only changes memory layout, not math',
    solution:
      'Chunking regroups the same prefix products: intra-chunk bands plus cross-chunk end-state handoffs multiply out to the identical recurrence. The test suite asserts equality to <1e-12 for chunk sizes 1, 3, 4, 7, 16, 64.',
    difficulty: 2,
  },
  {
    id: 'm6-q1',
    module: 'm6',
    type: 'mcq',
    prompt: 'Mamba-3\'s trapezoidal write blends which two terms?',
    choices: [
      'The states at t−1 and t',
      'The input writes (b·x) at t−1 and t',
      'The gate z at t−1 and t',
      'The outputs y at t−1 and t',
    ],
    answer: 'The input writes (b·x) at t−1 and t',
    solution:
      'h_t = α_t h_{t−1} + β_t (bx)_{t−1} + γ_t (bx)_t with β = (1−λ)Δα and γ = λΔ. Blending adjacent writes gives second-order accuracy and an implicit width-2 local window — which is why the standalone conv1d disappears.',
    difficulty: 2,
  },
  {
    id: 'm6-q2',
    module: 'm6',
    type: 'short',
    prompt: 'Why can a real, monotone-decayed state not represent parity, and what does Mamba-3 add that fixes it?',
    answer:
      'Real decays only scale the state up/down (no phase), so a linear readout of the state is a linear function of per-token features — parity is not linearly expressible. Mamba-3 adds complex (rotary) state dynamics via cumulative phase rotation on B/C (the RoPE trick), so cos(Θ) carries parity.',
    solution:
      'With rotation, the state carries e^{iΘ_t}; Θ_t = π·(#ones) makes cos(Θ_t) = ±1 the running parity. MambaLab\'s parity arena shows the euler flavor pinned at chance while the rotary flavor reaches ~100% (illustrative toy scale).',
    difficulty: 3,
  },
  {
    id: 'm6-q3',
    module: 'm6',
    type: 'numeric',
    prompt: 'SISO decode performs ~4·N MACs per token per layer. With rank-R MIMO (R=4) and N=128, how many MACs per token per layer?',
    answer: '2048',
    solution: '4·128·4 = 2048 MACs — 4× the arithmetic on the same state bytes moved through HBM, which is the whole point: decode is bandwidth-bound, so extra FLOPs hide under existing memory latency.',
    difficulty: 2,
  },
  {
    id: 'm7-q1',
    module: 'm7',
    type: 'short',
    prompt: 'Name the initialization ranges Mamba-style models use for the dt bias, and why log-uniform.',
    answer:
      'dt_bias is initialized (via inverse softplus) so dt is log-uniform spread across [dt_min, dt_max] ≈ [0.001, 0.1] — the model starts with a spectrum of per-channel memory timescales.',
    solution:
      'A log-uniform spread means some channels specialize to fine (short-memory) timescales and others to coarse (long-memory) ones from step one — a discrete analogue of S4\'s multi-scale initialization. Mamba-3 keeps the same recipe with the same defaults.',
    difficulty: 2,
  },
  {
    id: 'm7-q2',
    module: 'm7',
    type: 'mcq',
    prompt: 'Which statement about benchmark claims is defensible?',
    choices: [
      'Linear complexity always means lower latency',
      'A +2.2 downstream average at 1.5B proves superiority at every scale',
      'Paper-reported gains must be checked for data, scale, and kernel context',
      'Parity benchmarks decide production readiness',
    ],
    answer: 'Paper-reported gains must be checked for data, scale, and kernel context',
    solution:
      'The Mamba-3 paper\'s headline numbers (e.g., +2.2 vs Transformers at 1.5B on ~100B FineWeb-Edu tokens) describe a specific recipe and kernel generation; hardware maturity, retrieval-heavy workloads, and post-training all shift results. Module M7\'s evaluation caveats checklist walks each factor.',
    difficulty: 2,
  },
  {
    id: 'm8-q1',
    module: 'm8',
    type: 'short',
    prompt: 'Why do production stacks (Jamba, Granite 4.0, Nemotron-H) interleave a small fraction of full-attention layers into SSM stacks, and at what typical ratio?',
    answer:
      'Fixed-size states have an exact-retrieval ceiling (needle-in-a-haystack); periodic global attention layers restore exact lookup. Ratios around 6:1–9:1 (SSM:attention) are typical, with 5:1 also seen.',
    solution:
      'Recurrent layers stream cheaply at O(1) memory; a small number of attention layers carry exact retrieval where it matters. The ratio trades KV-cache growth (p99 latency, VRAM) against extraction accuracy — an SLA decision, not a universal constant.',
    difficulty: 2,
  },
  {
    id: 'm8-q2',
    module: 'm8',
    type: 'diagram',
    prompt: 'Draw the hybrid decision path: workload → retrieval intensity → layer mix → serving checks. (Worksheet L7)',
    answer:
      'Streaming/monitoring → pure or mostly-SSM; mixed retrieval → hybrid 6:1–9:1 with attention every k blocks; exact extraction over long docs → hybrid with stronger attention or external retrieval; then validate kernel maturity, KV budget, and p99 TTFT.',
    solution:
      'The worksheet expects the four-workload fork from Chapter 10 with the SLA gates (kernel maturity, KV budget, checkpoint availability) attached to each branch.',
    difficulty: 3,
  },
]

/** Export the bank as JSON. */
export function bankToJson(): string {
  return JSON.stringify({ bankVersion: 1, problems: PROBLEM_BANK }, null, 2)
}

/** Export the bank as CSV (choices joined with " | "). */
export function bankToCsv(): string {
  const head = 'id,module,type,prompt,choices,answer,difficulty'
  const esc = (s: string) => `"${s.replace(/"/g, '""')}"`
  const rows = PROBLEM_BANK.map((p) =>
    [p.id, p.module, p.type, p.prompt, p.choices ? p.choices.join(' | ') : '', p.answer, String(p.difficulty)]
      .map(esc)
      .join(','),
  )
  return `${head}\n${rows.join('\n')}`
}

export function problemsByModule(module: string): Problem[] {
  return PROBLEM_BANK.filter((p) => p.module === module)
}
