/**
 * rope.js — complex-valued state dynamics via the "RoPE trick".
 *
 * A real, monotone state (α real) can only grow or shrink — it cannot rotate.
 * Parity and modular-arithmetic tracking need phase. Mamba-3 gives the state a
 * complex structure: pairs of channels rotate by a data-dependent cumulative
 * angle Θ_t = Σ_{s≤t} θ_s while decaying by α_t:
 *
 *     h_t = α_t · R(θ_t) · h_{t-1} + w_t        (R = 2×2 rotation per pair)
 *
 * The paper's insight: you never need complex GPU kernels. Moving the cumulative
 * rotation into the write/read vectors — i.e., rotating B_s by −Θ_s and C_t by
 * −Θ_t before a plain real scan — is algebraically the same computation.
 * `complexPairScan` and `rotaryTrickScan` implement both views and the tests
 * assert they agree to float64 tolerance.
 */

/**
 * Rotate a 2-vector by angle θ (radians).
 * @param {[number, number]} v
 * @param {number} theta
 * @returns {[number, number]}
 */
export function rotate2(v, theta) {
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  return [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/**
 * True complex-state scan for a single pair (treated as one complex number).
 * Per step: h = α_t · e^{iθ_t} h + w_t ; readout y_t = Re(conj(c_t)·h_t).
 * Implemented with 2×2 real arithmetic (what the GPU actually does).
 *
 * @param {number[]} alphas      per-step decay magnitudes
 * @param {number[]} thetas      per-step rotation angles
 * @param {[number,number][]} ws per-step write vectors (complex writes as pairs)
 * @param {[number,number][]} cs per-step read vectors
 * @returns {{ hs: [number,number][], ys: number[] }}
 */
export function complexPairScan(alphas, thetas, ws, cs) {
  const L = alphas.length
  let hRe = 0
  let hIm = 0
  const hs = new Array(L)
  const ys = new Array(L)
  for (let t = 0; t < L; t++) {
    // h' = α·R(θ)·h  (rotation: [c −s; s c])
    const c = Math.cos(thetas[t])
    const s = Math.sin(thetas[t])
    const rRe = alphas[t] * (c * hRe - s * hIm)
    const rIm = alphas[t] * (s * hRe + c * hIm)
    hRe = rRe + ws[t][0]
    hIm = rIm + ws[t][1]
    hs[t] = [hRe, hIm]
    // y = Re(conj(c)·h) = cRe·hRe + cIm·hIm
    ys[t] = cs[t][0] * hRe + cs[t][1] * hIm
  }
  return { hs, ys }
}

/**
 * Equivalent "trick" view: absorb the cumulative rotation into B and C, then run
 * a plain real scan. Derivation (M6 §6.3): h_t = e^{iΘ_t}·ĝ_t with
 * ĝ_t = Σ_{s≤t} (Π_{r>s} α_r) e^{−iΘ_s} w_s, and
 * Re(conj(c_t)·h_t) = Re(conj(e^{−iΘ_t}c_t)·ĝ_t).
 *
 * @param {number[]} alphas
 * @param {number[]} thetas
 * @param {[number,number][]} ws
 * @param {[number,number][]} cs
 * @returns {{ hs: [number,number][], ys: number[] }}
 */
export function rotaryTrickScan(alphas, thetas, ws, cs) {
  const L = alphas.length
  // cumulative angles Θ_t
  const cum = new Array(L)
  let acc = 0
  for (let t = 0; t < L; t++) {
    acc += thetas[t]
    cum[t] = acc
  }
  // rotated writes/reads: b̃_s = e^{−iΘ_s} w_s, c̃_t = e^{−iΘ_t} c_t
  const wsT = ws.map((w, t) => rotate2(w, -cum[t]))
  const csT = cs.map((c, t) => rotate2(c, -cum[t]))
  // plain real scan with complex-style readout
  let gRe = 0
  let gIm = 0
  const hs = new Array(L)
  const ys = new Array(L)
  for (let t = 0; t < L; t++) {
    gRe = alphas[t] * gRe + wsT[t][0]
    gIm = alphas[t] * gIm + wsT[t][1]
    hs[t] = [gRe, gIm]
    ys[t] = csT[t][0] * gRe + csT[t][1] * gIm
  }
  return { hs, ys }
}

/**
 * Build a phase-encoded signal for the Parity demo: bit 1 emits a half-turn
 * (π radians), bit 0 emits nothing, so the running phase encodes parity as
 * cos(Θ): +1 for even counts, −1 for odd. The plain decayed sum cannot express
 * this; the rotating state carries it natively — the paper's parity result,
 * reproduced as illustrative modeling in the Mamba-3 Mechanics tab.
 * @param {number[]} bits
 * @returns {{ thetas: number[], parity: number[] }}
 */
export function parityPhases(bits) {
  const thetas = bits.map((b) => (b === 1 ? Math.PI : 0))
  const parity = []
  let p = 0
  for (const b of bits) {
    p ^= b
    parity.push(p)
  }
  return { thetas, parity }
}

/**
 * Phase trajectory helper for visualization: (magnitude, phase) per step.
 * @param {[number,number][]} hs
 * @returns {{ mags: number[], phases: number[] }}
 */
export function polarTrace(hs) {
  const mags = hs.map(([re, im]) => Math.hypot(re, im))
  const phases = hs.map(([re, im]) => Math.atan2(im, re))
  return { mags, phases }
}
