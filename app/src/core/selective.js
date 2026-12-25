/**
 * selective.js — selectivity: making Δ, B, C functions of the input.
 *
 * Mamba's key move (S6) is to let the recurrence parameters depend on the current
 * token, so the model learns a per-token policy for what to write, decay, and read.
 * This module implements a transparent toy policy used by the Selectivity
 * Playground and by curriculum Labs L1/L3:
 *
 *   token classes:  'store'  (digits)        → small Δ (write deep, decay slowly)
 *                   'ignore' (filler words) → large Δ (overwrite state quickly)
 *                   'neutral' (letters)     → medium Δ
 * Δ is produced by a softplus of a learned-style linear map (here: a hand-set
 * table with an interpolation knob so learners can ablate it), then clipped to
 * [dtMin, dtMax] exactly like Mamba's dt_bias initialization range.
 */
import { stepScalar } from './discretize.js'
import { softplus, sigmoid } from './linalg.js'

/** @typedef {'store'|'neutral'|'ignore'} TokenClass */

/**
 * Classify a toy token (single character) into a selectivity class.
 * @param {string} token
 * @returns {TokenClass}
 */
export function classifyToken(token) {
  if (/[0-9]/.test(token)) return 'store'
  if (/[ ,.;:!?]/.test(token)) return 'ignore'
  return 'neutral'
}

/**
 * Default per-class Δ table (continuous-rate scale). Larger Δ ⇒ faster forgetting
 * (alpha = e^{a·Δ} shrinks) and a stronger current-token write.
 * @type {Record<TokenClass, number>}
 */
export const DEFAULT_DT_TABLE = { store: 0.4, neutral: 1.2, ignore: 4.0 }

/**
 * @typedef {Object} SelectivityOptions
 * @property {Record<TokenClass, number>} [dtTable]      per-class continuous rates
 * @property {number} [ablate]                            0 = full selectivity, 1 = collapse all classes to the mean rate
 * @property {number} [dtMin=0.01]
 * @property {number} [dtMax=4]
 * @property {number} [a=-1]                              decay rate a (negative)
 */

/**
 * Build per-step selective parameters for a character sequence.
 * The softplus/sigmoid wrappers mirror how Mamba projects raw features into
 * positive Δ and (0,1) gates; here the "features" are the class table.
 * @param {string[]} tokens
 * @param {SelectivityOptions} [opts]
 * @returns {{ dts: number[], alphas: number[], classes: TokenClass[], writes: number[], gate: number[] }}
 */
export function buildSelectiveParams(tokens, opts = {}) {
  const table = opts.dtTable ?? DEFAULT_DT_TABLE
  const ablate = opts.ablate ?? 0
  const dtMin = opts.dtMin ?? 0.01
  const dtMax = opts.dtMax ?? 4
  const a = opts.a ?? -1

  const classes = tokens.map(classifyToken)
  const rawRates = classes.map((cls) => table[cls])
  const meanRate = rawRates.reduce((s, r) => s + r, 0) / rawRates.length
  const rates = rawRates.map((r) => r * (1 - ablate) + meanRate * ablate)

  const dts = rates.map((r) => {
    // softplus then clamp into [dtMin, dtMax] — mirrors Mamba's dt parameterization
    const sp = softplus(r)
    return Math.min(dtMax, Math.max(dtMin, sp))
  })
  const alphas = dts.map((dt) => Math.exp(a * dt))
  const writes = dts.map((dt, t) => {
    const cls = classes[t]
    // selective write strength: how much of the token enters the state
    const base = cls === 'store' ? 1.0 : cls === 'neutral' ? 0.6 : 0.25
    return base * sigmoid(dt) // sigmoid(dt): bigger step ⇒ more immediate write
  })
  const gate = dts.map((dt) => sigmoid(dt))
  return { dts, alphas, classes, writes, gate }
}

/**
 * Run the selective scalar recurrence over a sequence of numeric signals.
 * @param {number[]} xs
 * @param {SelectivityOptions} [opts]
 * @returns {{ hs: number[], dts: number[], alphas: number[], classes: TokenClass[] }}
 */
export function selectiveScan(xs, opts = {}) {
  const table = opts.dtTable ?? DEFAULT_DT_TABLE
  const ablate = opts.ablate ?? 0
  const values = Object.values(table)
  const meanRate = values.reduce((s, r) => s + r, 0) / values.length
  const a = opts.a ?? -1
  const dtMin = opts.dtMin ?? 0.01
  const dtMax = opts.dtMax ?? 4

  const classes = xs.map((x) => classifyToken(String(x)))
  const dts = classes.map((cls) => {
    const r = table[cls] * (1 - ablate) + meanRate * ablate
    return Math.min(dtMax, Math.max(dtMin, softplus(r)))
  })
  const hs = new Array(xs.length)
  let h = 0
  for (let t = 0; t < xs.length; t++) {
    const bx = xs[t] // b = 1 in the toy signal case
    h = stepScalar(h, 0, bx, a, dts[t], 'euler')
    hs[t] = h
  }
  return { hs, dts, alphas: dts.map((dt) => Math.exp(a * dt)), classes }
}

/**
 * Memory footprint helper: how much history survives to step T, as
 * Σ_t (Σ_{r=t+1..T} alpha_r) — the "effective memory length" viz number.
 * @param {number[]} alphas
 * @returns {{ effectiveMemory: number, halfLifeSteps: number }}
 */
export function memoryProfile(alphas) {
  const L = alphas.length
  // weight of token t in the final state (b=1): Π_{r=t+1..L-1} alpha_r · dt-ish
  const weights = new Array(L)
  let suffix = 1
  for (let t = L - 1; t >= 0; t--) {
    weights[t] = suffix
    suffix *= alphas[t]
  }
  const total = weights.reduce((s, w) => s + w, 0)
  // half-life: steps back until cumulative weight from the end exceeds half of total
  let acc = 0
  let halfLifeSteps = 0
  for (let t = L - 1; t >= 0; t--) {
    acc += weights[t]
    halfLifeSteps++
    if (acc >= total / 2) break
  }
  return { effectiveMemory: total, halfLifeSteps }
}
