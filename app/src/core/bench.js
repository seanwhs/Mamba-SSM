/**
 * bench.js — micro-timing utilities shared by the Duality Lab timing demo,
 * the Mamba-3 decode benchmark, and the Node smoke tests.
 */

/**
 * High-resolution monotonic clock in milliseconds.
 * @returns {number}
 */
export function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now()
  }
  // Node fallback
  return Number(process.hrtime.bigint()) / 1e6
}

/**
 * Run fn `reps` times (after `warmup` unmeasured runs) and return statistics.
 * @template T
 * @param {() => T} fn
 * @param {number} [reps=20]
 * @param {number} [warmup=3]
 * @returns {{ medianMs: number, minMs: number, maxMs: number, samples: number[] }}
 */
export function timeFn(fn, reps = 20, warmup = 3) {
  for (let i = 0; i < warmup; i++) fn()
  const samples = []
  for (let i = 0; i < reps; i++) {
    const t0 = nowMs()
    fn()
    samples.push(nowMs() - t0)
  }
  samples.sort((a, b) => a - b)
  return {
    medianMs: samples[Math.floor(reps / 2)],
    minMs: samples[0],
    maxMs: samples[reps - 1],
    samples,
  }
}

/**
 * Rough FLOP counters used by the decode benchmark (arithmetic intensity demo).
 * @param {number} dState state size (N)
 * @param {number} rank MIMO rank R (1 for SISO)
 * @param {number} heads number of heads (default 1)
 * @returns {{ sisoFlOps: number, mimoFlOps: number, intensityGain: number }}
 */
export function decodeFlops(dState, rank, heads = 1) {
  // SISO decode per layer, per token: state update ≈ 2·N MACs per head
  // (alpha·h and +b·x), plus rank-1 outer product ≈ 2·N — we count the
  // write/read mat-vec work as ~2·2·N per head.
  const sisoFlOps = heads * 4 * dState
  // MIMO rank-R: the write becomes a rank-R matmul: ~R× the MACs
  const mimoFlOps = heads * 4 * dState * rank
  return {
    sisoFlOps,
    mimoFlOps,
    intensityGain: mimoFlOps / sisoFlOps,
  }
}
