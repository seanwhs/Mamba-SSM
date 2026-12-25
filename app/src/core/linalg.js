/**
 * linalg.js — minimal vector/matrix helpers for MambaLab's numeric core.
 *
 * Deliberately dependency-free (plain ES module + JSDoc types) so that the
 * exact same code runs inside the browser bundle (via Vite) and under plain
 * Node (via tools/checks and tests/run-tests.mjs). All matrices are plain
 * arrays of arrays in row-major order. Everything runs in float64, matching
 * the NumPy training script (app/tools/train_recall.py).
 */

/** @typedef {number[]} Vec */
/** @typedef {number[][]} Mat */

/**
 * Dot product of two equal-length vectors.
 * @param {Vec} a
 * @param {Vec} b
 * @returns {number}
 */
export function dot(a, b) {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

/**
 * Matrix-vector product: y[i] = sum_j A[i][j] * v[j].
 * @param {Mat} A
 * @param {Vec} v
 * @returns {Vec}
 */
export function matVec(A, v) {
  const out = new Array(A.length)
  for (let i = 0; i < A.length; i++) out[i] = dot(A[i], v)
  return out
}

/**
 * Matrix-matrix product C = A @ B (A: m×n, B: n×p).
 * @param {Mat} A
 * @param {Mat} B
 * @returns {Mat}
 */
export function matMul(A, B) {
  const m = A.length
  const n = B.length
  const p = B[0].length
  const C = Array.from({ length: m }, () => new Array(p).fill(0))
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < n; k++) {
      const a = A[i][k]
      if (a === 0) continue
      const rowB = B[k]
      const rowC = C[i]
      for (let j = 0; j < p; j++) rowC[j] += a * rowB[j]
    }
  }
  return C
}

/**
 * Outer product of two vectors: O[i][j] = a[i] * b[j].
 * @param {Vec} a
 * @param {Vec} b
 * @returns {Mat}
 */
export function outer(a, b) {
  return a.map((ai) => b.map((bj) => ai * bj))
}

/**
 * Element-wise product (Hadamard) of equal-length vectors.
 * @param {Vec} a
 * @param {Vec} b
 * @returns {Vec}
 */
export function hadamard(a, b) {
  return a.map((ai, i) => ai * b[i])
}

/**
 * RMSNorm over a vector: v / sqrt(mean(v^2) + eps), optionally scaled by gamma.
 * This is the normalization Mamba-3 applies to the B and C projections (BCNorm).
 * @param {Vec} v
 * @param {number} [eps=1e-5]
 * @param {number} [gamma=1]
 * @returns {Vec}
 */
export function rmsNorm(v, eps = 1e-5, gamma = 1) {
  let acc = 0
  for (const x of v) acc += x * x
  const inv = gamma / Math.sqrt(acc / v.length + eps)
  return v.map((x) => x * inv)
}

/**
 * Softplus with clamping for very large inputs (avoids overflow):
 * softplus(x) = log(1 + e^x).
 * @param {number} x
 * @returns {number}
 */
export function softplus(x) {
  if (x > 30) return x
  return Math.log1p(Math.exp(x))
}

/**
 * Numerically stable sigmoid.
 * @param {number} x
 * @returns {number}
 */
export function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x))
  const e = Math.exp(x)
  return e / (1 + e)
}

/**
 * Cumulative product along an array (used to turn per-step decays into
 * multi-step decays, the backbone of the chunked SSD algorithm).
 * @param {number[]} alphas
 * @returns {number[]}
 */
export function cumprod(alphas) {
  const out = new Array(alphas.length)
  let acc = 1
  for (let i = 0; i < alphas.length; i++) {
    acc *= alphas[i]
    out[i] = acc
  }
  return out
}

/**
 * Mean absolute difference of two equal-length arrays of numbers
 * (used by the Duality Lab and by the verification tests).
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number}
 */
export function meanAbsDiff(a, b) {
  if (a.length !== b.length) throw new Error('meanAbsDiff: length mismatch')
  let s = 0
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i])
  return s / a.length
}

/**
 * Format a number with significant digits for display.
 * @param {number} x
 * @param {number} [digits=4]
 * @returns {string}
 */
export function fmt(x, digits = 4) {
  if (!Number.isFinite(x)) return String(x)
  if (x !== 0 && Math.abs(x) < 1e-4) return x.toExponential(2)
  return Number(x.toPrecision(digits)).toString()
}
