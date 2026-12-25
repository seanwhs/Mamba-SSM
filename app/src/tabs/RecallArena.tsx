/**
 * RecallArena — M6/M7 lab. Loads the four toy models trained by
 * app/tools/train_recall.py (weights JSON shipped with the bundle) and lets you
 * run episodes: associative recall (keys/values) and parity tracking, comparing
 * the euler (Mamba-2-style) and rotary (Mamba-3-style) flavors side by side.
 * Everything runs client-side; the weights are static sample data.
 */
import { useEffect, useMemo, useState } from 'react'
import { Plot, Pill, Segmented } from '../components/ui'
import { loadModelJson, forward, recallEpisode, parityEpisode, type ToyModelJson } from '../core/recall'

type Task = 'recall' | 'parity'
type Loaded = Record<string, ToyModelJson>

const KEYS = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
const VALUES = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8']
const BITS = [0, 1]

export default function RecallArena() {
  const [models, setModels] = useState<Loaded>({})
  const [error, setError] = useState<string | null>(null)
  const [task, setTask] = useState<Task>('recall')
  const [episode, setEpisode] = useState<string[]>([])
  const [expected, setExpected] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    const names = ['recall-euler', 'recall-rotary', 'parity-euler', 'parity-rotary']
    Promise.all(
      names.map((n) =>
        fetch(`./weights/${n}.json`)
          .then((r) => {
            if (!r.ok) throw new Error(`weights/${n}.json: HTTP ${r.status}`)
            return r.json()
          })
          .then((j) => [n, loadModelJson(j)] as const),
      ),
    )
      .then((entries) => {
        if (alive) setModels(Object.fromEntries(entries))
      })
      .catch((e) => {
        if (alive) setError(String(e))
      })
    return () => {
      alive = false
    }
  }, [])

  function randomEpisode(t: Task): { tokens: string[]; target: string } {
    const rnd = (n: number) => Math.floor(Math.random() * n)
    if (t === 'recall') {
      const keys = [...KEYS].sort(() => Math.random() - 0.5).slice(0, 3)
      const pairs = keys.map((k) => [k, VALUES[rnd(8)]] as [string, string])
      const q = pairs[rnd(3)]
      return { tokens: recallEpisode(pairs, q[0]), target: q[1] }
    }
    const bits = Array.from({ length: 8 }, () => BITS[rnd(2)])
    const parity = bits.reduce((acc, b) => acc ^ b, 0)
    return { tokens: parityEpisode(bits), target: parity === 1 ? 'P1' : 'P0' }
  }

  function newRound(t: Task) {
    const { tokens, target } = randomEpisode(t)
    setEpisode(tokens)
    setExpected(target)
  }

  useEffect(() => {
    newRound('recall')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const results = useMemo(() => {
    if (!episode.length) return null
    const out: Record<string, ReturnType<typeof forward>> = {}
    for (const [name, model] of Object.entries(models)) {
      if (model.meta.task === task) out[name] = forward(model, episode)
    }
    return out
  }, [models, episode, task])

  const taskModels = Object.values(models).filter((m) => m.meta.task === task)
  const euler = taskModels.find((m) => m.meta.flavor === 'euler')
  const rotary = taskModels.find((m) => m.meta.flavor === 'rotary')

  const taskOptions = [
    { value: 'recall' as Task, label: 'Associative recall' },
    { value: 'parity' as Task, label: 'Parity tracking' },
  ]

  return (
    <div className="mlb-grid">
      <div className="panel" role="group" aria-label="arena controls">
        <h2>Recall Arena</h2>
        <p className="sub">
          Two tiny models (P=8, D=8, one layer) trained on synthetic tasks by{' '}
          <code>app/tools/train_recall.py</code>. The euler model uses a Mamba-2-style monotone
          state; the rotary model adds Mamba-3's trapezoid + cumulative phase rotation.
          Illustrative modeling — tiny scale on purpose.
        </p>
        {error && (
          <p role="alert">
            <Pill tone="bad">weights unavailable</Pill> {error}
          </p>
        )}
        <div className="ctl">
          <label>Task</label>
          <Segmented options={taskOptions} value={task} onChange={(t) => { setTask(t); newRound(t) }} ariaLabel="arena task" />
        </div>
        <button className="btn primary" onClick={() => newRound(task)}>
          New random episode
        </button>
        {episode.length > 0 && (
          <div className="seq-chips" aria-live="polite">
            {episode.map((t, i) => (
              <span key={i} className={`chip ${/K\d|QUERY/.test(t) ? 'store' : ''}`}>{t}</span>
            ))}
            {expected && (
              <span className="chip" style={{ color: '#34d399', borderColor: '#34d399' }}>
                expected: {expected}
              </span>
            )}
          </div>
        )}
      </div>

      {results && Object.keys(results).length > 0 && (
        <div className="mlb-grid cols-2">
          {(['recall-euler', 'recall-rotary', 'parity-euler', 'parity-rotary'] as const)
            .filter((k) => results[k])
            .map((k) => {
              const r = results[k]
              const model = models[k]
              const ok = r.predicted === expected
              const label =
                model.meta.task === 'recall'
                  ? model.meta.flavor === 'euler'
                    ? 'Euler flavor (Mamba-2-style state)'
                    : 'Rotary flavor (Mamba-3-style state)'
                  : model.meta.flavor === 'euler'
                    ? 'Euler flavor on parity'
                    : 'Rotary flavor on parity'
              return (
                <div className="panel" key={k}>
                  <h2>{label}</h2>
                  <p>
                    {ok ? <Pill tone="ok">correct</Pill> : <Pill tone="bad">wrong</Pill>}{' '}
                    predicts <b>{r.predicted}</b>
                    {model.meta.task === 'parity' && model.meta.flavor === 'euler' && (
                      <span className="sub"> — parity needs phase, which a monotone state cannot hold</span>
                    )}
                  </p>
                  <Plot
                    height={140}
                    series={[
                      { points: r.trace.map((t) => t.stateMag[0]), color: '#22d3ee', label: '‖H‖ channel 1' },
                      { points: r.trace.map((t) => (t.thetaCum ?? 0) / Math.PI), color: '#a78bfa', label: 'Θ(t)/π', dash: true },
                    ]}
                    xLabel="token position"
                    caption={`state trace ${k}`}
                  />
                  <div className="readout">
                    eval accuracy (from training, {model.meta.trainedSteps} steps):{' '}
                    <b>{(model.meta.evalAccuracy * 100).toFixed(1)}%</b>
                  </div>
                </div>
              )
            })}
        </div>
      )}

      {euler && rotary && (
        <div className="panel">
          <h2>Training stories (accuracy curves from the NumPy trainer)</h2>
          <div className="mlb-grid cols-2">
            <div>
              <h3>{euler.meta.task} · euler</h3>
              <Plot
                height={140}
                series={[
                  { points: euler.meta.accuracyCurve.map((p) => p.trainAcc), color: '#22d3ee', label: 'train' },
                  { points: euler.meta.accuracyCurve.map((p) => p.evalAcc), color: '#34d399', label: 'eval' },
                ]}
                caption="euler accuracy curve"
              />
            </div>
            <div>
              <h3>{rotary.meta.task} · rotary</h3>
              <Plot
                height={140}
                series={[
                  { points: rotary.meta.accuracyCurve.map((p) => p.trainAcc), color: '#22d3ee', label: 'train' },
                  { points: rotary.meta.accuracyCurve.map((p) => p.evalAcc), color: '#34d399', label: 'eval' },
                ]}
                caption="rotary accuracy curve"
              />
            </div>
          </div>
          <p className="sub">
            The workbook's Lab L5 walks through reproducing these runs (CPU, minutes, NumPy
            only). The parity gap between flavors is the curriculum's flagship demonstration of
            why phase matters — and why Mamba-3's authors made complex state a headline
            feature.
          </p>
        </div>
      )}
    </div>
  )
}
