/**
 * discretize.js — turning continuous state space equations into discrete recurrences.
 *
 * The continuous SSM is
 *     h'(t) = A h(t) + B x(t),   y(t) = C h(t)
 * (scalar-A / SISO form here; Mamba-2 uses scalar-times-identity, which is the
 * same math repeated across channels).
 *
 * Three discretizations are implemented, matching the curriculum:
 *  - 'euler'     exponential-Euler (Mamba-1/2 style): h_t = (1 + a·dt) h + dt·b·x_t
 *                (as used with the re-parameterized decay alpha = exp(a·dt) in practice)
 *  - 'zoh'       zero-order hold (exact for input held constant over the step):
 *                h_t = e^{a·dt} h + ((e^{a·dt} − 1)/a)·b·x_t
 *  - 'trapezoid' exponential-trapezoidal rule (Mamba-3):
 *                h_t = alpha·h + beta·(b·x)_{t-1} + gamma·(b·x)_t
 *                with alpha = e^{a·dt}, beta = (1−lambda)·dt·e^{a·dt}, gamma = lambda·dt
 *
 * Every function here is pure so tests can verify invariants (e.g., ZOH is exact
 * for constant input; trapezoid is second-order accurate as lambda → 1/2).
 */

/**
 * @typedef {'euler'|'zoh'|'trapezoid'} DiscretMode
 */

/**
 * Compute the single-step decay alpha = e^{a·dt} (all modes use this).
 * @param {number} a continuous decay rate (negative for stability)
 * @param {number} dt step size
 * @returns {number}
 */
export function decayAlpha(a, dt) {
  return Math.exp(a * dt)
}

/**
 * One discrete step of the SISO recurrence.
 * @param {number} h previous state
 * @param {number} bxPrev write term from the previous step, b·x at t−1
 * @param {number} bxCurrent write term at the current step, b·x
 * @param {number} a continuous decay rate
 * @param {number} dt step size
 * @param {DiscretMode} mode
 * @param {number} [lambda=0.5] trapezoidal blend gate (only used by 'trapezoid')
 * @returns {number} new state
 */
export function stepScalar(h, bxPrev, bxCurrent, a, dt, mode, lambda = 0.5) {
  const alpha = decayAlpha(a, dt)
  switch (mode) {
    case 'euler':
      // alpha·h + dt·b·x  — the Mamba-1/2 recurrence
      // (alpha = e^{a dt} is the re-parameterized (1 + a dt); see M2 §2.4)
      return alpha * h + dt * bxCurrent
    case 'zoh':
      // exact when the input is constant over the step:
      // ((e^{a dt} − 1)/a)·b·x, with the a→0 limit handled by expm1
      return alpha * h + (Math.expm1(a * dt) / a) * bxCurrent
    case 'trapezoid': {
      const beta = (1 - lambda) * dt * alpha
      const gamma = lambda * dt
      return alpha * h + beta * bxPrev + gamma * bxCurrent
    }
    default:
      throw new Error(`stepScalar: unknown mode ${mode}`)
  }
}

/**
 * Impulse-response kernel k_0..k_{L-1} of an LTI SSM under a discretization.
 * (Constant a, b, dt — this is what makes the convolution view valid.)
 * k_s is the state response s steps after a unit impulse, i.e. y(s) with b=c=1.
 *
 * @param {number} a continuous decay rate
 * @param {number} dt step size
 * @param {number} L kernel length
 * @param {DiscretMode} mode
 * @param {number} [lambda=0.5]
 * @returns {number[]}
 */
export function ltiKernel(a, dt, L, mode, lambda = 0.5) {
  const k = new Array(L)
  const alpha = decayAlpha(a, dt)
  // write weights w0 (current step) and wPrev (previous step, trapezoid only)
  let w0
  let wPrev = 0
  switch (mode) {
    case 'euler':
      w0 = dt
      break
    case 'zoh':
      w0 = Math.expm1(a * dt) / a
      break
    case 'trapezoid':
      w0 = lambda * dt
      wPrev = (1 - lambda) * dt * alpha
      break
    default:
      throw new Error(`ltiKernel: unknown mode ${mode}`)
  }
  for (let s = 0; s < L; s++) {
    if (mode === 'euler') k[s] = w0 * Math.pow(alpha, s)
    else if (mode === 'zoh') k[s] = w0 * Math.pow(alpha, s)
    else k[s] = s === 0 ? w0 : Math.pow(alpha, s - 1) * (w0 * alpha + wPrev)
  }
  return k
}

/**
 * Direct (naive) convolution of a signal with a kernel — the "convolution view"
 * of the SSM. O(L²); the scan view computes the same values in O(L).
 * @param {number[]} signal
 * @param {number[]} kernel
 * @returns {number[]}
 */
export function convolve(signal, kernel) {
  const L = signal.length
  const out = new Array(L).fill(0)
  for (let t = 0; t < L; t++) {
    let acc = 0
    for (let s = 0; s <= t; s++) acc += kernel[t - s] * signal[s]
    out[t] = acc
  }
  return out
}

/**
 * Approximate integral of |f'| over [x0, x1] by trapezoid sampling — used in the
 * Discretization Studio to show discretization error shrinking like dt² when the
 * trapezoidal rule is used, vs dt for Euler.
 * @param {(x: number) => number} f
 * @param {number} x0
 * @param {number} x1
 * @param {number} n intervals
 * @returns {number}
 */
export function trapezoidIntegral(f, x0, x1, n) {
  const h = (x1 - x0) / n
  let acc = 0.5 * (f(x0) + f(x1))
  for (let i = 1; i < n; i++) acc += f(x0 + i * h)
  return acc * h
}
