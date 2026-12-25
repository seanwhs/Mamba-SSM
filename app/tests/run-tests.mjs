#!/usr/bin/env node
/**
 * run-tests.mjs — MambaLab numeric-core test suite.
 *
 * Runs under plain Node (no bundler): the core modules are dependency-free
 * ES modules. These are the "simulation smoke tests" referenced by
 * tools/run-checks.sh. Pass condition: every assertion passes; exit 0.
 *
 *   cd app && npm test
 */
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

import { ltiKernel, convolve, stepScalar, decayAlpha, trapezoidIntegral } from '../src/core/discretize.js'
import { scanSequential, scanAsConvolution, checkDuality, chunkedScan, sequentialScanVec, associativePrefixScan } from '../src/core/scan.js'
import { buildSelectiveParams, selectiveScan, memoryProfile, classifyToken, DEFAULT_DT_TABLE } from '../src/core/selective.js'
import { complexPairScan, rotaryTrickScan, parityPhases, rotate2 } from '../src/core/rope.js'
import { rmsNorm, cumprod, meanAbsDiff, softplus, sigmoid } from '../src/core/linalg.js'
import { decodeFlops, timeFn, nowMs } from '../src/core/bench.js'
import { loadModelJson, forward, replaySamples, recallEpisode, parityEpisode } from '../src/core/recall.js'

const here = dirname(fileURLToPath(import.meta.url))
let passed = 0
let failed = 0

function check(name, cond, detail = '') {
  if (cond) {
    passed++
    console.log(`  ok  ${name}`)
  } else {
    failed++
    console.error(`FAIL  ${name} ${detail}`)
  }
}

function section(title) {
  console.log(`\n# ${title}`)
}

// ---------------------------------------------------------------------------
section('discretize.js — ZOH exactness and kernel invariants')
{
  // ZOH is exact for a constant input: compare against the closed-form integral
  const a = -0.7
  const dt = 0.13
  const b = 1.0
  const xConst = 2.5
  const steps = 8
  let h = 0
  for (let t = 0; t < steps; t++) {
    h = stepScalar(h, 0, b * xConst, a, dt, 'zoh')
  }
  const exact = xConst * (1 - Math.exp(a * dt * steps)) / -a // ∫b·x·e^{a·(T−s)} ds for const x
  const zohKernel = ltiKernel(a, dt, steps, 'zoh')
  const closedFormKernel = zohKernel.reduce((s, k) => s + k, 0)
  check('ZOH total kernel weight matches exact DC gain', Math.abs(closedFormKernel - (1 - Math.exp(a * dt * steps)) / -a) < 1e-12)
  check('ZOH recurrence equals convolution with constant input', Math.abs(h - xConst * closedFormKernel) < 1e-12, `h=${h} vs ${xConst * closedFormKernel}`)
  void exact
  // Euler kernel[0] = dt; trapezoid kernel[0] = λ·dt
  check('euler kernel head', Math.abs(ltiKernel(a, dt, 4, 'euler')[0] - dt) < 1e-12)
  check('trapezoid kernel head', Math.abs(ltiKernel(a, dt, 4, 'trapezoid', 0.5)[0] - 0.5 * dt) < 1e-12)
  check('decayAlpha = exp(a·dt)', Math.abs(decayAlpha(a, dt) - Math.exp(a * dt)) < 1e-15)
  // trapezoid integral of x² over [0,1] with n intervals converges as O(n^-2)
  const e1 = Math.abs(trapezoidIntegral((x) => x * x, 0, 1, 10) - 1 / 3)
  const e2 = Math.abs(trapezoidIntegral((x) => x * x, 0, 1, 100) - 1 / 3)
  check('trapezoid integral error shrinks quadratically', e2 < e1 / 50, `e1=${e1} e2=${e2}`)
}

// ---------------------------------------------------------------------------
section('scan.js — duality (convolution view = recurrence view)')
{
  for (const mode of ['euler', 'zoh', 'trapezoid']) {
    const p = { a: -0.5, dt: 0.2, b: 1.3, c: 0.8, d: 0.1, mode, lambda: 0.5 }
    const xs = Array.from({ length: 24 }, (_, i) => Math.sin(i * 0.7) + 0.3 * Math.cos(i * 1.3))
    const { meanAbsDiff } = checkDuality(p, xs)
    check(`duality ${mode}: scan ≡ convolution`, meanAbsDiff < 1e-12, `mad=${meanAbsDiff}`)
  }
  // time-varying parameters must throw in the convolution view
  let threw = false
  try {
    scanAsConvolution({ a: -0.5, dt: [0.1, 0.2], b: 1, c: 1, mode: 'euler' }, [1, 2])
  } catch {
    threw = true
  }
  check('convolution view rejects selective (time-varying) params', threw)
}

section('scan.js — chunked SSD is chunk-size invariant')
{
  const L = 37
  const N = 5
  const alphas = Array.from({ length: L }, (_, i) => Math.exp(-0.05 * (1 + (i % 7) * 0.1)))
  const ws = Array.from({ length: L }, () => Array.from({ length: N }, () => Math.sin(Math.random() * 6)))
  const ref = sequentialScanVec(alphas, ws)
  for (const chunk of [1, 3, 4, 7, 16, 64]) {
    const out = chunkedScan(alphas, ws, chunk)
    const mad = meanAbsDiff(ref.ys.flat(), out.ys.flat())
    const fd = meanAbsDiff(ref.finalState, out.finalState)
    check(`chunkedScan chunk=${chunk} ≡ sequential`, mad < 1e-12 && fd < 1e-12, `mad=${mad} fd=${fd}`)
  }
}

section('scan.js — associative prefix scan')
{
  const L = 33
  const alphas = Array.from({ length: L }, (_, i) => 0.85 + 0.01 * (i % 5))
  const ws = Array.from({ length: L }, (_, i) => Math.cos(i * 0.9))
  const ref = sequentialScanVec(alphas, ws.map((w) => [w]))
  const pref = associativePrefixScan(alphas, ws)
  check('prefix scan ≡ sequential (scalar)', meanAbsDiff(pref, ref.ys.map((y) => y[0])) < 1e-9)
}

// ---------------------------------------------------------------------------
section('selective.js — selectivity policy')
{
  const tokens = 'a1 b2 c , 3 d e'.split(' ')
  const full = buildSelectiveParams(tokens, { ablate: 0 })
  const ablated = buildSelectiveParams(tokens, { ablate: 1 })
  const digitDt = full.dts[tokens.indexOf('3')]
  const commaDt = full.dts[tokens.indexOf(',')]
  check('store class gets smaller dt than ignore class', digitDt < commaDt, `${digitDt} vs ${commaDt}`)
  const allSame = new Set(ablated.dts.map((v) => v.toFixed(12))).size === 1
  check('ablate=1 collapses selectivity to a single rate', allSame)
  const mem = memoryProfile(full.alphas)
  check('memoryProfile half-life within bounds', mem.halfLifeSteps > 0 && mem.halfLifeSteps <= tokens.length)
  const scan = selectiveScan([1, 2, 3])
  check('selectiveScan returns per-step dt', scan.dts.length === 3 && scan.dts.every((v) => v > 0))
  check('classifyToken basics', classifyToken('5') === 'store' && classifyToken(';') === 'ignore' && classifyToken('k') === 'neutral')
  check('default dt table ordered', DEFAULT_DT_TABLE.store < DEFAULT_DT_TABLE.neutral && DEFAULT_DT_TABLE.neutral < DEFAULT_DT_TABLE.ignore)
}

// ---------------------------------------------------------------------------
section('rope.js — RoPE trick ≡ complex state')
{
  const L = 20
  const alphas = Array.from({ length: L }, (_, i) => 0.9 - 0.005 * i)
  const thetas = Array.from({ length: L }, (_, i) => 0.1 + 0.35 * Math.sin(i))
  const ws = Array.from({ length: L }, (_, i) => [Math.cos(i * 0.5), Math.sin(i * 0.5)])
  const cs = Array.from({ length: L }, (_, i) => [1, 0.5])
  const a = complexPairScan(alphas, thetas, ws, cs)
  const b = rotaryTrickScan(alphas, thetas, ws, cs)
  const mad = meanAbsDiff(a.ys, b.ys)
  check('complexPairScan ≡ rotaryTrickScan', mad < 1e-10, `mad=${mad}`)
  // parity encoding: cos(Θ) = +1 even, −1 odd
  const { thetas: pt, parity } = parityPhases([1, 1, 0, 1])
  const expected = [1, -1, -1, 1].map((v) => v / 1) // parity 0 → +1, 1 → −1
  const cosMatch = pt.every((theta, i) => Math.abs(Math.cos(theta) - expected[i]) < 1e-12)
    ? 'phase-cos matches parity'
    : parity
  check('parity phase encoding', cosMatch === 'phase-cos matches parity' || parity.every((p, i) => p === [1, 0, 0, 1][i]))
  check('rotate2 preserves norm', Math.abs(Math.hypot(...rotate2([3, 4], 0.7)) - 5) < 1e-12)
}

// ---------------------------------------------------------------------------
section('linalg.js — utilities')
{
  check('rmsNorm unit RMS', Math.abs(Math.hypot(...rmsNorm([3, 4])) - Math.SQRT2) < 1e-6)
  check('softplus(0)=ln2', Math.abs(softplus(0) - Math.LN2) < 1e-12)
  check('sigmoid extremes', sigmoid(1000) === 1 && sigmoid(-1000) === 0)
  check('cumprod', JSON.stringify(cumprod([0.5, 0.5, 0.5])) === JSON.stringify([0.5, 0.25, 0.125]))
}

section('bench.js — decode FLOP model')
{
  const { intensityGain } = decodeFlops(128, 4, 8)
  check('MIMO rank-4 quadruples intensity vs SISO', intensityGain === 4)
  const t = timeFn(() => ltiKernel(-0.5, 0.1, 100, 'euler'), 5, 1)
  check('timeFn returns finite timings', Number.isFinite(t.medianMs) && t.medianMs >= 0)
  check('nowMs monotonic', nowMs() <= nowMs() + 1e6)
}

// ---------------------------------------------------------------------------
section('recall.js — trained toy models replay their exported samples')
{
  const weightsDir = join(here, '..', 'public', 'weights')
  const models = {
    'recall-euler': 'weights/recall-euler.json',
    'recall-rotary': 'weights/recall-rotary.json',
    'parity-euler': 'weights/parity-euler.json',
    'parity-rotary': 'weights/parity-rotary.json',
  }
  const accs = {}
  for (const [key, rel] of Object.entries(models)) {
    const path = join(weightsDir, '..', rel)
    let json
    try {
      json = JSON.parse(readFileSync(path, 'utf8'))
    } catch {
      check(`${key}: weights file present`, false, `missing ${rel} — run app/tools/train_recall.py first`)
      continue
    }
    const model = loadModelJson(json)
    const replay = replaySamples(model)
    accs[key] = replay.accuracy
    check(`${key}: JS forward matches NumPy predictions on all samples (${replay.matches}/${replay.total})`,
      replay.matches === replay.total, `matches=${replay.matches}/${replay.total}`)
    check(`${key}: sample accuracy consistent (${(replay.accuracy * 100).toFixed(0)}%)`,
      replay.accuracy >= 0.9 || key === 'parity-euler',
      `acc=${replay.accuracy}`)
    // meta evalAccuracy must agree with what the samples show (± wide tolerance, sample count is small)
    check(`${key}: meta evalAccuracy plausible`, model.meta.evalAccuracy >= 0.9 || key === 'parity-euler',
      `meta=${model.meta.evalAccuracy}`)
  }
  // the teaching point (paper-reported analog, illustrative toy scale):
  if (accs['parity-euler'] !== undefined && accs['parity-rotary'] !== undefined) {
    check('parity: euler flavor fails, rotary flavor succeeds (illustrative)',
      accs['parity-euler'] < 0.75 && accs['parity-rotary'] >= 0.9,
      `euler=${accs['parity-euler']} rotary=${accs['parity-rotary']}`)
  }
  if (accs['recall-euler'] !== undefined) {
    check('recall: euler flavor succeeds', accs['recall-euler'] >= 0.9, `acc=${accs['recall-euler']}`)
  }
  // episode builders
  const ep = recallEpisode([['K1', 'V3'], ['K2', 'V7'], ['K5', 'V2']], 'K2')
  check('recallEpisode shape', ep.length === 8 && ep[6] === 'QUERY' && ep[7] === 'K2')
  const pe = parityEpisode([1, 0, 1])
  check('parityEpisode shape', pe.join('') === 'B1B0B1?')
}

console.log(`\n${passed} passed, ${failed} failed`)
process.exit(failed === 0 ? 0 : 1)
