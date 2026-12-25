/**
 * scan.js — the two views of an SSM: recurrence (scan) and convolution — plus the
 * chunked SSD algorithm that makes training parallel.
 *
 * This module is the computational backbone of the Duality Lab and the SSD Chunk
 * Visualizer, and the reference implementation for tutorial Parts 2–4.
 *
 * Conventions: SISO scalar state per channel. `xs` is the input sequence; `a` is
 * the decay rate (a < 0 for stability); `dt` may be scalar (LTI) or per-step
 * (time-varying); `b`, `c` may be scalars (LTI) or per-step arrays (selective).
 * The convolution view is only exact in the LTI case — that limitation is itself
 * a teaching point (M3 §3.5).
 */
import { decayAlpha, stepScalar, ltiKernel, convolve } from './discretize.js'
import { cumprod, meanAbsDiff } from './linalg.js'

/**
 * @typedef {Object} SsmParams
 * @property {number} a                    decay rate (constant across steps here)
 * @property {number|number[]} dt          step size(s)
 * @property {number|number[]} b           input matrix entries
 * @property {number|number[]} c           readout entries
 * @property {number} [d=0]                per-step skip (feed-through) term
 * @property {'euler'|'zoh'|'trapezoid'} mode
 * @property {number} [lambda=0.5]         trapezoidal gate (mode='trapezoid')
 */

/** @param {number|number[]} v @param {number} t @returns {number} */
function at(v, t) {
  return Array.isArray(v) ? v[t] : v
}

/**
 * Sequential (recurrent) view — O(L).
 * @param {SsmParams} p
 * @param {number[]} xs
 * @returns {{ hs: number[], ys: number[] }}
 */
export function scanSequential(p, xs) {
  const L = xs.length
  const hs = new Array(L)
  const ys = new Array(L)
  let h = 0
  let bxPrev = 0
  for (let t = 0; t < L; t++) {
    const bx = at(p.b, t) * xs[t]
    h = stepScalar(h, bxPrev, bx, p.a, at(p.dt, t), p.mode, p.lambda ?? 0.5)
    bxPrev = bx
    hs[t] = h
    ys[t] = at(p.c, t) * h + (p.d ?? 0) * xs[t]
  }
  return { hs, ys }
}

/**
 * Convolution view — O(L²) naive but parallel; exact only for LTI inputs
 * (scalar a, b, c, dt). Time-varying inputs throw with a helpful message.
 * @param {SsmParams} p
 * @param {number[]} xs
 * @returns {number[]}
 */
export function scanAsConvolution(p, xs) {
  if (Array.isArray(p.dt) || Array.isArray(p.b) || Array.isArray(p.c)) {
    throw new Error(
      'scanAsConvolution: convolution view requires LTI parameters (scalar dt, b, c). Selective models have no static kernel — use scanSequential.',
    )
  }
  const L = xs.length
  const kernel = ltiKernel(p.a, /** @type {number} */ (p.dt), L, p.mode, p.lambda ?? 0.5)
  const gain = /** @type {number} */ (p.b) * /** @type {number} */ (p.c)
  const d = p.d ?? 0
  return convolve(xs, kernel).map((v, t) => gain * v + d * xs[t])
}

/**
 * Duality check: run both views and report the max/mean discrepancy.
 * @param {SsmParams} p LTI parameters
 * @param {number[]} xs
 * @returns {{ meanAbsDiff: number, ysScan: number[], ysConv: number[] }}
 */
export function checkDuality(p, xs) {
  const ysConv = scanAsConvolution(p, xs)
  const { ys } = scanSequential(p, xs)
  return { meanAbsDiff: meanAbsDiff(ys, ysConv), ysScan: ys, ysConv }
}

/**
 * Chunked SSD for scalar-alpha (scalar-times-identity) recurrences — the Mamba-2
 * / Mamba-3 training algorithm. Instead of stepping token by token, the sequence
 * is split into chunks of size `chunkSize`; inside a chunk all contributions are
 * computed with one triangular matrix multiply, and chunks exchange only their
 * final states sequentially.
 *
 * For h_t = alpha_t·h_{t-1} + w_t (scalar alpha per step, vector state):
 *   h_t = (Π_{r=1..t} alpha_r)·h_0 + Σ_{s≤t} (Π_{s<r≤t} alpha_r)·w_s
 * The double product is a lower-triangular "decay matrix" M[t][s] — a semiseparable
 * matrix, which is exactly the attention-mask shape of State Space Duality.
 *
 * @param {number[]} alphas per-step decay (0 < alpha ≤ 1), same for all state channels
 * @param {number[][]} ws per-step write vectors [L][N]
 * @param {number} chunkSize
 * @param {number[]} [h0] initial state (defaults to zeros)
 * @returns {{ ys: number[][], finalState: number[] }}
 */
export function chunkedScan(alphas, ws, chunkSize, h0) {
  const L = alphas.length
  const N = ws[0].length
  let carry = h0 ? Float64Array.from(h0) : new Float64Array(N)
  const ys = new Array(L)
  for (let start = 0; start < L; start += chunkSize) {
    const end = Math.min(start + chunkSize, L)
    const len = end - start
    // within-chunk decay products, computed from log-space prefix sums
    const logAlpha = new Array(len)
    const logPrefix = new Array(len) // logPrefix[i] = sum of log(alpha[start..start+i])
    for (let i = 0; i < len; i++) logAlpha[i] = Math.log(Math.max(alphas[start + i], 1e-300))
    let acc = 0
    for (let i = 0; i < len; i++) {
      acc += logAlpha[i]
      logPrefix[i] = acc
    }
    // intra-chunk writes: Y_local[t] = Σ_{s<=t} exp(logPrefix[t]−logPrefix[s]) · w_s
    const yLocal = Array.from({ length: len }, () => new Float64Array(N))
    for (let ti = 0; ti < len; ti++) {
      const row = yLocal[ti]
      for (let si = 0; si <= ti; si++) {
        const decay = Math.exp(logPrefix[ti] - logPrefix[si])
        const w = ws[start + si]
        for (let n = 0; n < N; n++) row[n] += decay * w[n]
      }
    }
    // contribution of the carried state: decay over the whole prefix up to t
    for (let ti = 0; ti < len; ti++) {
      const decay = Math.exp(logPrefix[ti])
      const row = yLocal[ti]
      for (let n = 0; n < N; n++) row[n] += decay * carry[n]
    }
    for (let ti = 0; ti < len; ti++) ys[start + ti] = Array.from(yLocal[ti])
    // final state of the chunk (all writes, correctly decayed) is the next carry
    carry = yLocal[len - 1]
  }
  return { ys, finalState: Array.from(carry) }
}

/**
 * Reference sequential scan matching chunkedScan's contract (for tests & viz).
 * @param {number[]} alphas
 * @param {number[][]} ws
 * @param {number[]} [h0]
 * @returns {{ ys: number[][], finalState: number[] }}
 */
export function sequentialScanVec(alphas, ws, h0) {
  const L = alphas.length
  const N = ws[0].length
  let h = h0 ? Float64Array.from(h0) : new Float64Array(N)
  const ys = new Array(L)
  for (let t = 0; t < L; t++) {
    for (let n = 0; n < N; n++) h[n] = alphas[t] * h[n] + ws[t][n]
    ys[t] = Array.from(h)
  }
  return { ys, finalState: Array.from(h) }
}

/**
 * Parallel-scan (Blelloch-style) prefix combine for scalar decays — used in the
 * Duality Lab timing demo to show how a recurrence becomes parallel. Combines
 * pairs of (alpha, w) associates: (a2·a1, a2·w1 + w2). O(L) work, O(log L) depth.
 * @param {number[]} alphas
 * @param {number[]} ws scalar writes
 * @returns {number[]} prefix states h_1..h_L (assuming h_0 = 0)
 */
export function associativePrefixScan(alphas, ws) {
  const L = alphas.length
  const A = alphas.slice()
  const W = ws.slice()
  // merge the segment ending at `left` into the segment ending at `right`
  const combine = (left, right) => {
    W[right] = A[right] * W[left] + W[right]
    A[right] = A[left] * A[right]
  }
  // up-sweep: build a balanced binary tree of (alpha, w) pairs
  let stride = 1
  for (; stride < L; stride *= 2) {
    for (let i = 2 * stride - 1; i < L; i += 2 * stride) combine(i - stride, i)
  }
  // down-sweep: complete the prefixes the up-sweep left partial
  for (stride /= 2; stride >= 1; stride /= 2) {
    for (let i = 3 * stride - 1; i < L; i += 2 * stride) combine(i - stride, i)
  }
  return W
}

export { decayAlpha, cumprod }
