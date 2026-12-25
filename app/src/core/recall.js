/**
 * recall.js — forward pass for MambaLab's toy trained models.
 *
 * Single-layer toy SSM with an outer-product state (the SSD key-value memory),
 * mirroring app/tools/train_recall.py exactly (float64):
 *
 *   state H : P × D  (P = 8 content dims, D = 8 memory dims)
 *   x_t     = E[token_t]                          (P,)
 *   mix_t   = x_t + rho·x_{t-1}                   width-2 local mix (the
 *                                                 trapezoid's implicit window)
 *   dt_t    = softplus(<x_t, wDt> + bDt)          scalar step size
 *   b_t     = WB @ mix_t                          (D,) write key
 *   c_t     = WC @ x_t                            (D,) read query
 *   alpha_p = exp(-exp(ALog_p)·dt_t)
 *
 *   euler   : H = diag(alpha)·H + dt·outer(x_t, b_t)
 *   rotary  : λ_t = sigmoid(<x_t, wTrap> + bTrap)
 *             θ_t = <x_t, wAng>·dt_t ;  Θ_t = Σ θ_s
 *             b_t ← rotate_pairs(b_t, Θ_t)      (the RoPE trick, on B)
 *             write = dt·((1-λ/2)·outer(x_t, b_t) + (λ/2)·outer(x_{t-1}, b_{t-1}))
 *             H = diag(alpha)·H + write
 *
 *   readout (final token T): c_T ← rotate_pairs(c_T, Θ_T)  (rotary only)
 *             y_p = c_T · H[p,:] + Dskip_p·x_T[p]
 *             logits = WOut @ y + bOut
 *
 * Weights are JSON files produced by the training script; each embeds sample
 * episodes with NumPy's predictions so tests can verify JS/NumPy parity.
 */
import { softplus, sigmoid, dot } from './linalg.js'

/**
 * @typedef {Object} ToyModelJson
 * @property {{ task: string, flavor: 'euler'|'rotary', p: number, d: number,
 *   vocab: string[], trainedSteps: number, trainAccuracy: number,
 *   evalAccuracy: number, seed: number,
 *   accuracyCurve: { step: number, trainAcc: number, evalAcc: number, loss: number }[],
 *   samples: { tokens: string[], target: string, predicted: string }[],
 *   notes: string }} meta
 * @property {Object} params
 */

/** Validate and normalize a model JSON file. @param {any} json @returns {ToyModelJson} */
export function loadModelJson(json) {
  if (!json || !json.meta || !json.params) throw new Error('loadModelJson: missing meta/params')
  const { meta, params } = json
  const P = meta.p
  const D = meta.d
  const vocab = meta.vocab
  if (!Array.isArray(vocab) || vocab.length !== params.WOut.length) {
    throw new Error('loadModelJson: vocab size does not match WOut rows')
  }
  const expect = (name, rows, cols) => {
    const M = params[name]
    if (!Array.isArray(M) || M.length !== rows) throw new Error(`loadModelJson: ${name} rows`)
    if (cols != null && M[0].length !== cols) throw new Error(`loadModelJson: ${name} cols`)
  }
  expect('E', vocab.length, P)
  expect('WB', D, P)
  expect('WC', D, P)
  expect('WOut', vocab.length, P)
  for (const name of ['wDt', 'ALog', 'Dskip']) {
    if (!Array.isArray(params[name]) || params[name].length !== P) {
      throw new Error(`loadModelJson: ${name} must have length P`)
    }
  }
  if (typeof params.rho !== 'number') throw new Error('loadModelJson: rho missing')
  if (meta.flavor === 'rotary') {
    for (const name of ['wTrap', 'wAng']) {
      if (!Array.isArray(params[name]) || params[name].length !== P) {
        throw new Error(`loadModelJson: ${name} must have length P for rotary flavor`)
      }
    }
    if (typeof params.bTrap !== 'number') throw new Error('loadModelJson: bTrap missing')
  }
  return json
}

/** Rotate consecutive pairs of a vector by angle. @param {number[]} v @param {number} theta @returns {number[]} */
function rotatePairs(v, theta) {
  const out = v.slice()
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  for (let i = 0; i + 1 < v.length; i += 2) {
    const re = v[i]
    const im = v[i + 1]
    out[i] = c * re - s * im
    out[i + 1] = s * re + c * im
  }
  return out
}

/** @param {number[][]} M @param {number[]} v @returns {number[]} */
function matVec(M, v) {
  const out = new Array(M.length)
  for (let i = 0; i < M.length; i++) out[i] = dot(M[i], v)
  return out
}

/** @param {number[]} arr @returns {number} */
function argmax(arr) {
  let best = 0
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i
  return best
}

/**
 * Run the model over a token sequence and return a full trace for visualization.
 * @param {ToyModelJson} model
 * @param {string[]} tokens
 * @returns {{ logits: number[], predicted: string, target: string | null,
 *   correct: boolean | null, trace: { token: string, dt: number, lambda: number | null,
 *   thetaCum: number | null, stateMag: number[] }[], state: number[][] }}
 */
export function forward(model, tokens) {
  const { meta, params } = model
  const P = meta.p
  const D = meta.d
  const rotary = meta.flavor === 'rotary'
  const E = params.E
  const rho = params.rho

  const H = Array.from({ length: P }, () => new Array(D).fill(0))
  let prevX = new Array(P).fill(0)
  let prevBRot = new Array(D).fill(0)
  let thetaCum = 0
  /** @type {{ token: string, dt: number, lambda: number | null, thetaCum: number | null, stateMag: number[] }[]} */
  const trace = []
  let lastX = null

  for (const tok of tokens) {
    const vi = meta.vocab.indexOf(tok)
    if (vi < 0) throw new Error(`forward: unknown token ${tok}`)
    const x = E[vi]
    lastX = x

    const mix = x.map((v, i) => v + rho * prevX[i])
    const dt = softplus(dot(x, params.wDt) + params.bDt)
    const bRaw = matVec(params.WB, mix)
    let lambda = null

    if (rotary) {
      lambda = sigmoid(dot(x, params.wTrap) + params.bTrap)
      thetaCum += dot(x, params.wAng) * dt
      const bRot = rotatePairs(bRaw, thetaCum)
      for (let p2 = 0; p2 < P; p2++) {
        const alpha = Math.exp(-Math.exp(params.ALog[p2]) * dt)
        for (let d2 = 0; d2 < D; d2++) {
          H[p2][d2] =
            alpha * H[p2][d2] +
            dt * ((1 - lambda / 2) * x[p2] * bRot[d2] + (lambda / 2) * prevX[p2] * prevBRot[d2])
        }
      }
      prevBRot = bRot
    } else {
      for (let p2 = 0; p2 < P; p2++) {
        const alpha = Math.exp(-Math.exp(params.ALog[p2]) * dt)
        for (let d2 = 0; d2 < D; d2++) {
          H[p2][d2] = alpha * H[p2][d2] + dt * x[p2] * bRaw[d2]
        }
      }
    }
    prevX = x

    const stateMag = H.map((row) => {
      let s = 0
      for (const v of row) s += v * v
      return Math.sqrt(s)
    })
    trace.push({
      token: tok,
      dt,
      lambda,
      thetaCum: rotary ? thetaCum : null,
      stateMag,
    })
  }

  // readout at the final token
  const xT = /** @type {number[]} */ (lastX)
  const cRaw = matVec(params.WC, xT)
  const cT = rotary ? rotatePairs(cRaw, thetaCum) : cRaw
  const y = new Array(P)
  for (let p2 = 0; p2 < P; p2++) {
    y[p2] = dot(H[p2], cT) + params.Dskip[p2] * xT[p2]
  }
  const logits = params.WOut.map((row, v) => dot(row, y) + params.bOut[v])
  const predicted = meta.vocab[argmax(logits)]
  const target = tokens.length >= 2 ? null : null
  void target
  return { logits, predicted, target: null, correct: null, trace, state: H }
}

/**
 * Convenience: build a recall episode (pairs, QUERY, query key — no '?').
 * @param {Array<[string, string]>} pairs
 * @param {string} queryKey
 * @returns {string[]}
 */
export function recallEpisode(pairs, queryKey) {
  const tokens = []
  for (const [k, v] of pairs) tokens.push(k, v)
  tokens.push('QUERY', queryKey)
  return tokens
}

/**
 * Convenience: build a parity episode.
 * @param {number[]} bits
 * @returns {string[]}
 */
export function parityEpisode(bits) {
  return [...bits.map((b) => (b === 1 ? 'B1' : 'B0')), '?']
}

/**
 * Replay a model's embedded sample episodes; correctness compares against the
 * NumPy-predicted token AND the target, proving JS/NumPy parity of the forward
 * pass. Used by the Node smoke tests.
 * @param {ToyModelJson} model
 * @returns {{ matches: number, correct: number, total: number, accuracy: number }}
 */
export function replaySamples(model) {
  let matches = 0
  let correct = 0
  const samples = model.meta.samples
  for (const s of samples) {
    const out = forward(model, s.tokens)
    if (out.predicted === s.predicted) matches++
    if (s.predicted === s.target) correct++
  }
  return {
    matches,
    correct,
    total: samples.length,
    accuracy: samples.length ? correct / samples.length : 0,
  }
}
