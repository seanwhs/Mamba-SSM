/**
 * DiscretizationStudio — M2 lab. Watch one continuous equation become three
 * different recurrences (Euler / ZOH / trapezoid) and see the discretization
 * error for yourself.
 */
import { useMemo, useState } from 'react'
import { Plot, Slider, Segmented } from '../components/ui'
import { ltiKernel } from '../core/discretize'

type Mode = 'euler' | 'zoh' | 'trapezoid'

export default function DiscretizationStudio() {
  const [mode, setMode] = useState<Mode>('euler')
  const [a, setA] = useState(-1.0)
  const [dt, setDt] = useState(0.25)
  const [lambda, setLambda] = useState(0.5)
  const [freq, setFreq] = useState(1.4)

  const kernelRef = useMemo(() => ltiKernel(a, 0.01, 400, 'zoh'), [a]) // near-continuous reference
  const kernel = useMemo(() => ltiKernel(a, dt, 80, mode, lambda), [a, dt, mode, lambda])

  // impulse response of the discrete system sampled on a fine grid
  const signal = useMemo(() => {
    const L = 80
    return Array.from({ length: L }, (_, t) =>
      Math.exp(-0.25 * t * 0.12) * Math.sin(2 * Math.PI * freq * t * 0.06),
    )
  }, [freq])

  const outRef = useMemo(() => {
    const ref = ltiKernel(a, 0.005, 800, 'zoh')
    const out: number[] = []
    for (let t = 0; t < 80; t++) {
      let acc = 0
      for (let s = 0; s <= t; s++) acc += ref[t * 10 - s * 10] * signal[s]
      out.push(acc * 0.005 * 10) // scale to compare with coarse steps
    }
    return out
  }, [a, signal])

  const outCoarse = useMemo(() => {
    const out: number[] = []
    for (let t = 0; t < 80; t++) {
      let acc = 0
      for (let s = 0; s <= t; s++) acc += kernel[t - s] * signal[s]
      out.push(acc)
    }
    return out
  }, [kernel, signal])

  const err = useMemo(() => {
    let s = 0
    for (let t = 0; t < outRef.length; t++) s += Math.abs(outRef[t] - outCoarse[t])
    return s / outRef.length
  }, [outRef, outCoarse])

  void kernelRef
  const modeOptions = [
    { value: 'euler' as Mode, label: 'Exponential-Euler' },
    { value: 'zoh' as Mode, label: 'Zero-Order Hold' },
    { value: 'trapezoid' as Mode, label: 'Exponential-Trapezoidal' },
  ]

  return (
    <div className="mlb-grid cols-controls">
      <div className="panel" role="group" aria-label="controls">
        <h2>Controls</h2>
        <p className="sub">
          The continuous SSM h′(t) = a·h(t) + b·x(t) must become a recurrence. HOW you
          discretize decides how much physics survives.
        </p>
        <div className="ctl">
          <label id="mode-label">Discretization rule</label>
          <Segmented options={modeOptions} value={mode} onChange={setMode} ariaLabel="discretization rule" />
        </div>
        <Slider label="decay rate a" min={-4} max={-0.05} step={0.05} value={a} onChange={setA} format={(v) => v.toFixed(2)} />
        <Slider label="step size Δ" min={0.02} max={1.5} step={0.01} value={dt} onChange={setDt} format={(v) => v.toFixed(2)} />
        <Slider
          label="trapezoid gate λ"
          min={0}
          max={1}
          step={0.01}
          value={lambda}
          onChange={setLambda}
          format={(v) => v.toFixed(2)}
        />
        <Slider label="input frequency" min={0.2} max={3} step={0.1} value={freq} onChange={setFreq} format={(v) => v.toFixed(1)} />
        <div className="readout" aria-live="polite">
          decay per step α = e^(a·Δ) = <b>{Math.exp(a * dt).toFixed(4)}</b>
          <br />
          mean |coarse − fine| error = <b>{err.toFixed(5)}</b>
        </div>
        <div className="note">
          Drop Δ large and λ = 1 (pure Euler): the output rings and drifts. Slide λ to 0.5
          (trapezoid): same Δ, dramatically less error — second-order accuracy. This is the
          system-level reason Mamba-3 upgraded its discretizer while keeping the SSD training
          algorithm intact.
        </div>
      </div>
      <div className="mlb-grid">
        <div className="panel">
          <h2>Impulse-response kernel</h2>
          <p className="sub">k_s = how strongly an input from s steps ago touches the state today.</p>
          <Plot
            height={200}
            series={[
              { points: kernel, color: '#22d3ee', label: `kernel (${mode}, Δ=${dt.toFixed(2)})` },
            ]}
            xLabel="lag s (steps)"
            caption="discrete SSM impulse-response kernel"
          />
        </div>
        <div className="panel">
          <h2>Output: fine reference vs coarse discretization</h2>
          <p className="sub">
            Both recurrences process the same input; the fine grid (Δ=0.005) approximates the
            continuous system.
          </p>
          <Plot
            height={200}
            series={[
              { points: outRef, color: '#8fa3c4', label: 'fine reference (Δ=0.005)', dash: true },
              { points: outCoarse, color: '#a78bfa', label: `coarse (${mode}, Δ=${dt.toFixed(2)})` },
            ]}
            xLabel="step t"
            caption="discretization error comparison"
          />
        </div>
      </div>
    </div>
  )
}
