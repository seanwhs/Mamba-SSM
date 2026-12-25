/**
 * MechanicsTab — M6 lab. The three Mamba-3 pillars, made tangible:
 *   1. exponential-trapezoidal discretization (λ gate blends two writes),
 *   2. complex state via cumulative phase rotation on B/C (the RoPE trick),
 *   3. MIMO rank-R decode (more FLOPs per byte of state moved).
 * All three run on real implementations from src/core/.
 */
import { useMemo, useState } from 'react'
import { Plot, Slider, Segmented, Pill } from '../components/ui'
import { complexPairScan, rotaryTrickScan, parityPhases, polarTrace } from '../core/rope'
import { ltiKernel, stepScalar } from '../core/discretize'
import { decodeFlops, timeFn } from '../core/bench'

export default function MechanicsTab() {
  const [lambda, setLambda] = useState(0.5)
  const [rank, setRank] = useState(4)
  const [dState, setDState] = useState(128)
  const [phaseStep, setPhaseStep] = useState(Math.PI / 2)

  // -- pillar 1: trapezoid vs euler kernel on one step size
  const [a] = useState(-0.6)
  const [dtv] = useState(0.5)
  const kernEuler = useMemo(() => ltiKernel(a, dtv, 40, 'euler'), [a, dtv])
  const kernTrap = useMemo(() => ltiKernel(a, dtv, 40, 'trapezoid', lambda), [a, dtv, lambda])

  // trapezoid error vs Euler on a smooth ODE, sampled at several dt
  const errCurve = useMemo(() => {
    const f = (x: number) => Math.exp(-x) // y' = -y, y(0)=1 → exact e^-x
    const dts = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    const eulerErr: number[] = []
    const trapErr: number[] = []
    const xEnd = 2.0
    for (const h of dts) {
      let he = 1
      let ht = 1
      let htPrev = 1 // f(x_{t-1})
      let prevF = 1
      for (let x = 0; x < xEnd - 1e-9; x += h) {
        const fe = -he
        he = stepScalar(he, 0, he, -1, h, 'euler')
        void fe
        const fNew = -ht
        ht = stepScalar(ht, 0, ht, -1, h, 'trapezoid', 0.5)
        prevF = fNew
        void htPrev
        void prevF
      }
      eulerErr.push(Math.abs(he - Math.exp(-xEnd)))
      trapErr.push(Math.abs(ht - Math.exp(-xEnd)))
    }
    return { dts, eulerErr, trapErr }
  }, [])

  // -- pillar 2: rotation carries parity
  const bits = useMemo(() => [1, 0, 1, 1, 0, 1, 0, 0, 1, 1], [])
  const parity = useMemo(() => parityPhases(bits), [bits])
  const rotScan = useMemo(() => {
    const L = bits.length
    const ws: [number, number][] = bits.map(() => [0.8, 0])
    const cs: [number, number][] = bits.map(() => [1, 0])
    const alphas = bits.map(() => 0.99)
    const thetas = parity.thetas.map((th) => (th > 0 ? phaseStep : 0))
    void L
    const c = complexPairScan(alphas, thetas, ws, cs)
    const r = rotaryTrickScan(alphas, thetas, ws, cs)
    return { c, r }
  }, [bits, parity, phaseStep])
  const polar = useMemo(() => polarTrace(rotScan.c.hs), [rotScan])

  // -- pillar 3: MIMO decode arithmetic intensity (real timing of a scan loop)
  const mimoBench = useMemo(() => {
    const flops = decodeFlops(dState, rank, 8)
    const siso = timeFn(() => {
      let h = 0
      for (let i = 0; i < dState * 8; i++) h += 0.99 * h + 1
      return h
    }, 10, 2)
    const mimo = timeFn(() => {
      let h = 0
      for (let i = 0; i < dState * 8 * rank; i++) h += 0.99 * h + 1
      return h
    }, 10, 2)
    return { flops, siso, mimo }
  }, [dState, rank])

  return (
    <div className="mlb-grid">
      <div className="mlb-grid cols-2">
        <div className="panel">
          <h2>Pillar 1 · Exponential-trapezoidal discretization</h2>
          <p className="sub">
            h_t = α·h + β·(bx)_t−1 + γ·(bx)_t with β = (1−λ)Δα, γ = λΔ. λ = 1 is Euler; λ = ½
            is second-order accurate.
          </p>
          <Slider label="trapezoid gate λ" min={0} max={1} step={0.01} value={lambda} onChange={setLambda} format={(v) => v.toFixed(2)} />
          <Plot
            height={165}
            series={[
              { points: kernEuler, color: '#8fa3c4', label: 'Euler kernel (Δ=0.5)', dash: true },
              { points: kernTrap, color: '#22d3ee', label: `trapezoid kernel (λ=${lambda.toFixed(2)})` },
            ]}
            xLabel="lag s"
            caption="euler vs trapezoid kernel"
          />
          <div className="readout" aria-live="polite">
            global error on y′=−y at x=2: euler <b>{errCurve.eulerErr[2].toExponential(2)}</b> vs
            trapezoid <b>{errCurve.trapErr[2].toExponential(2)}</b> (Δ=0.4)
          </div>
          <div className="note">
            Because the write now straddles two tokens, Mamba-3's state transition itself does
            local mixing — the standalone causal conv1d of Mamba-1/2 disappears, and with it a
            kernel launch and a conv-state buffer at decode time.
          </div>
        </div>
        <div className="panel">
          <h2>Pillar 2 · Complex state via the RoPE trick</h2>
          <p className="sub">
            Phase increments per bit-1; read cos(Θ) from the rotating state — parity falls out.
            Real decays cannot oscillate; this is why Mamba-2 fails parity tasks.
          </p>
          <Slider
            label="phase step per bit-1"
            min={0}
            max={Math.PI}
            step={Math.PI / 32}
            value={phaseStep}
            onChange={setPhaseStep}
            format={(v) => `${((v / Math.PI) * 180).toFixed(0)}°`}
          />
          <Plot
            height={165}
            series={[
              { points: polar.mags, color: '#34d399', label: '|h| (rotating state)' },
              { points: rotScan.c.ys, color: '#a78bfa', label: 'readout = cos component' },
            ]}
            xLabel="bit position"
            caption="rotating state carries parity"
          />
          <div className="readout">
            complex view ≡ RoPE-trick view: max diff ={' '}
            <b>{rotScan.c.ys.map((v, i) => Math.abs(v - rotScan.r.ys[i])).reduce((m, v) => Math.max(m, v), 0).toExponential(2)}</b>
          </div>
          <div className="note">
            Two implementations, one answer: the true 2×2-rotation scan and the trick view
            (rotate B/C by the cumulative angle, then run a plain real scan) agree to float64 —
            exactly the equivalence the paper proves and our Node tests assert.
          </div>
        </div>
      </div>
      <div className="mlb-grid cols-2">
        <div className="panel">
          <h2>Pillar 3 · MIMO decode: turning idle FLOPs into accuracy</h2>
          <p className="sub">
            Decode is memory-bandwidth bound: the state tensor moves through HBM every token.
            Rank-R writes do R× the math on the same bytes — nearly free accuracy.
          </p>
          <div className="ctl">
            <label>MIMO rank R</label>
            <Segmented
              ariaLabel="MIMO rank"
              options={[1, 2, 4, 8].map((r) => ({ value: String(r), label: `R=${r}` }))}
              value={String(rank)}
              onChange={(v) => setRank(Number(v))}
            />
          </div>
          <Slider label="state size (d_state)" min={32} max={256} step={32} value={dState} onChange={setDState} />
          <div className="kv" aria-live="polite">
            <span>SISO MACs / token / layer</span>
            <span>{mimoBench.flops.sisoFlOps}</span>
            <span>MIMO MACs / token / layer</span>
            <span>{mimoBench.flops.mimoFlOps}</span>
            <span>arithmetic-intensity gain</span>
            <span>×{mimoBench.flops.intensityGain}</span>
            <span>loop timing SISO vs MIMO×R</span>
            <span>{mimoBench.siso.medianMs.toFixed(2)} vs {mimoBench.mimo.medianMs.toFixed(2)} ms</span>
          </div>
          <p className="sub">
            Paper-reported context: Mamba-3 (MIMO) matches Mamba-2's quality with half the
            state size (64 vs 128) — halving decode memory traffic. Those are their reported
            numbers, not ours; this tab is illustrative modeling.
          </p>
        </div>
        <div className="panel">
          <h2>How the three pillars compose</h2>
          <p className="sub">One block, end to end (module M6 §6.5):</p>
          <pre className="readout" style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{`x → RMSNorm → in_proj (fused)
   ├─ z (gate)          (d_inner)
   ├─ x/B/C/dt/A/λ/θ    (projections)
RMSNorm on B, C  (BCNorm) + biases
cumulative angle Θ from dt·θ_proj
b ← rot(b, Θ),  c ← rot(c, Θ)
h_t = α h_{t-1} + β w_{t-1} + γ w_t     (trapezoid, rank-R writes)
y_t = c_t · h_t + D·x_t
out = out_proj( y ⊙ SiLU(z) )`}</pre>
          <p>
            <Pill tone="ok">no conv1d</Pill>
            <Pill tone="ok">constant decode state</Pill>
            <Pill tone="warn">state must be cached incl. Θ and w_prev</Pill>
          </p>
          <p className="sub">
            Inference cache per layer: SSM state (B,H,P,D), previous trapezoid write
            (Bx_prev), and the running angle — three things Mamba-2 never carried. The
            community JAX implementation names them explicitly in its Mamba3Cache.
          </p>
        </div>
      </div>
    </div>
  )
}
