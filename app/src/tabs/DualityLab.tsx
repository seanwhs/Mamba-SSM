/**
 * DualityLab — M3 lab. The same SSM computed three ways: sequential scan,
 * convolution, and an associative parallel scan — numerically identical,
 * radically different execution stories.
 */
import { useMemo, useState } from 'react'
import { Plot, Slider, Segmented, Pill } from '../components/ui'
import { scanSequential, scanAsConvolution, checkDuality, associativePrefixScan } from '../core/scan'
import { stepScalar } from '../core/discretize'
import { timeFn } from '../core/bench'

type Mode = 'euler' | 'zoh' | 'trapezoid'

function makeSignal(L: number) {
  return Array.from({ length: L }, (_, t) => Math.sin(t * 0.6) + 0.4 * Math.cos(t * 1.7) + (t % 11 === 0 ? 2 : 0))
}

export default function DualityLab() {
  const [mode, setMode] = useState<Mode>('euler')
  const [a, setA] = useState(-0.4)
  const [dtv, setDtv] = useState(0.3)
  const [len, setLen] = useState(256)

  const xs = useMemo(() => makeSignal(len), [len])
  const params = useMemo(
    () => ({ a, dt: dtv, b: 1.2, c: 0.9, d: 0.05, mode, lambda: 0.5 }),
    [a, dtv, mode],
  )

  const scan = useMemo(() => scanSequential(params, xs), [params, xs])
  const duality = useMemo(() => {
    try {
      return checkDuality(params, xs)
    } catch {
      return null
    }
  }, [params, xs])
  const prefix = useMemo(() => {
    const { b, c, d, lambda } = params
    // per-step write terms, then the same readout as the other two views
    const ws = xs.map((x, t) => stepScalar(0, t ? b * xs[t - 1] : 0, b * x, a, dtv, mode, lambda))
    const hs = associativePrefixScan(Array(len).fill(Math.exp(a * dtv)), ws)
    return hs.map((h, t) => c * h + d * xs[t])
  }, [params, a, dtv, mode, len, xs])

  const timings = useMemo(() => {
    const tSeq = timeFn(() => scanSequential(params, xs), 12, 2)
    const tConv = timeFn(() => scanAsConvolution(params, xs), 8, 1)
    const tPrefix = timeFn(() => associativePrefixScan(Array(len).fill(Math.exp(a * dtv)), xs), 12, 2)
    return { tSeq, tConv, tPrefix }
  }, [params, xs, a, dtv, len])

  const modeOptions = [
    { value: 'euler' as Mode, label: 'Euler' },
    { value: 'zoh' as Mode, label: 'ZOH' },
    { value: 'trapezoid' as Mode, label: 'Trapezoid' },
  ]

  return (
    <div className="mlb-grid cols-controls">
      <div className="panel" role="group" aria-label="controls">
        <h2>Controls</h2>
        <p className="sub">
          One recurrence, three execution models. Change the parameters: all three outputs stay
          identical — duality is exact, not an approximation.
        </p>
        <div className="ctl">
          <label>Discretization</label>
          <Segmented options={modeOptions} value={mode} onChange={setMode} ariaLabel="discretization rule" />
        </div>
        <Slider label="decay rate a" min={-2} max={-0.05} step={0.05} value={a} onChange={setA} format={(v) => v.toFixed(2)} />
        <Slider label="step size Δ" min={0.05} max={1} step={0.01} value={dtv} onChange={setDtv} format={(v) => v.toFixed(2)} />
        <Slider label="sequence length L" min={32} max={1024} step={32} value={len} onChange={setLen} />
        <div className="readout" aria-live="polite">
          max |scan − conv| ={' '}
          <b>{duality ? duality.meanAbsDiff.toExponential(2) : 'selective mode — no kernel'}</b>
        </div>
        <h3>Measured in your browser (illustrative)</h3>
        <div className="kv">
          <span>sequential O(L)</span>
          <span>{timings.tSeq.medianMs.toFixed(2)} ms</span>
          <span>convolution O(L²)</span>
          <span>{timings.tConv.medianMs.toFixed(2)} ms</span>
          <span>prefix scan O(log L)</span>
          <span>{timings.tPrefix.medianMs.toFixed(2)} ms</span>
        </div>
        <div className="note">
          On a CPU the O(L²) convolution is genuinely parallel work and often beats a
          sequential scan at these lengths — on a GPU the same argument, applied to
          tensor cores, is why the convolution/SSD view wins for training. Watch the
          crossover move as you change L.
        </div>
      </div>
      <div className="mlb-grid">
        <div className="panel">
          <h2>Three views, one output</h2>
          <p className="sub">
            scan vs convolution vs associative prefix scan — curves overlap exactly.
          </p>
          <Plot
            height={210}
            series={[
              { points: scan.ys, color: '#22d3ee', label: 'sequential scan' },
              { points: duality ? duality.ysConv : [], color: '#fbbf24', label: 'convolution (dashed)', dash: true },
              { points: prefix, color: '#a78bfa', label: 'prefix scan (dotted)', dash: true },
            ]}
            xLabel="step t"
            caption="duality equivalence plot"
          />
          <p>
            <Pill tone="ok">exact to float64</Pill>
            <Pill>conv view needs LTI</Pill>
            <Pill tone={timings.tPrefix.medianMs < timings.tSeq.medianMs ? 'ok' : 'warn'}>
              parallel depth O(log L)
            </Pill>
          </p>
        </div>
        <div className="panel">
          <h2>The state trajectory h_t</h2>
          <p className="sub">What the recurrence holds in memory after each token.</p>
          <Plot
            height={180}
            series={[{ points: scan.hs, color: '#34d399', label: 'h(t)' }]}
            xLabel="step t"
            caption="state trajectory"
          />
          <p className="sub">
            The kernel is a single geometric ribbon; that is what "LTI" means. The moment
            Δ, b, or c start depending on the token (M4), this curve stops being a convolution —
            the scan view survives, the kernel view does not.
          </p>
        </div>
      </div>
    </div>
  )
}
