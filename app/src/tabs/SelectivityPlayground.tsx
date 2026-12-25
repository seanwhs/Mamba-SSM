/**
 * SelectivityPlayground — M4 lab. Input-dependent Δ: the model's policy for what
 * to remember. Ablate selectivity and watch memory either flood or forget.
 */
import { useMemo, useState } from 'react'
import { Plot, Slider, Pill } from '../components/ui'
import { buildSelectiveParams, memoryProfile } from '../core/selective'
import { scanSequential } from '../core/scan'

const SENTENCES = [
  'the code is 4 2 and then 7 , reset , and 9',
  'log 3 events , wait , then log 8 and 1',
  'remember 6 ; ignore this part ; recall 5',
]

function tokensOf(s: string) {
  return s.split(' ').filter(Boolean)
}

export default function SelectivityPlayground() {
  const [sentenceIdx, setSentenceIdx] = useState(0)
  const [ablate, setAblate] = useState(0)

  const tokens = useMemo(() => tokensOf(SENTENCES[sentenceIdx]), [sentenceIdx])
  const sel = useMemo(() => buildSelectiveParams(tokens, { ablate }), [tokens, ablate])
  const scan = useMemo(
    () =>
      scanSequential({
        a: -1,
        dt: sel.dts,
        b: sel.writes,
        c: tokens.map(() => 1),
        mode: 'euler',
      }, tokens.map((t) => (/[0-9]/.test(t) ? Number(t) : /[a-z]/.test(t[0]) ? 1 : 0))),
    [tokens, sel],
  )
  const mem = useMemo(() => memoryProfile(sel.alphas), [sel])

  return (
    <div className="mlb-grid cols-controls">
      <div className="panel" role="group" aria-label="controls">
        <h2>Controls</h2>
        <p className="sub">
          Mamba's move: Δ becomes a function of the token. Digits should sink deep into state;
          filler should be forgotten fast. Here the policy is a transparent per-class table.
        </p>
        <div className="ctl">
          <label htmlFor="sentence-select">Input sentence</label>
          <select
            id="sentence-select"
            className="btn"
            value={sentenceIdx}
            onChange={(e) => setSentenceIdx(Number(e.target.value))}
          >
            {SENTENCES.map((s, i) => (
              <option key={s} value={i}>{s}</option>
            ))}
          </select>
        </div>
        <Slider
          label="selectivity ablation"
          min={0}
          max={1}
          step={0.05}
          value={ablate}
          onChange={setAblate}
          format={(v) => (v === 0 ? 'full selectivity' : v === 1 ? 'collapsed (one Δ fits all)' : `${Math.round(v * 100)}% collapsed`)}
        />
        <div className="readout" aria-live="polite">
          effective memory = <b>{mem.effectiveMemory.toFixed(2)}</b> token-weights ·
          half-life ≈ last <b>{mem.halfLifeSteps}</b> steps
        </div>
        <div className="note">
          At full selectivity, digits get small Δ (their writes persist) while punctuation gets
          large Δ (state overwritten). Slide ablation to 100%: every token gets the average Δ —
          the model can no longer both keep digits AND flush noise. This tension is why
          selectivity, not raw size, is Mamba's core idea.
        </div>
      </div>
      <div className="mlb-grid">
        <div className="panel">
          <h2>Per-token step size Δ_t</h2>
          <p className="sub">Token classes: cyan = store (digits), rose = ignore (punctuation).</p>
          <div className="seq-chips">
            {tokens.map((t, i) => (
              <span key={i} className={`chip ${sel.classes[i]}`} title={`Δ=${sel.dts[i].toFixed(2)}`}>
                {t} · {sel.dts[i].toFixed(2)}
              </span>
            ))}
          </div>
          <Plot
            height={170}
            series={[{ points: sel.dts, color: '#a78bfa', label: 'Δ per token' }]}
            markers={tokens.map((_, i) => ({
              x: i,
              y: sel.dts[i],
              color: sel.classes[i] === 'store' ? '#22d3ee' : sel.classes[i] === 'ignore' ? '#fb7185' : '#8fa3c4',
            }))}
            xLabel="token position"
            caption="per-token step size"
          />
        </div>
        <div className="panel">
          <h2>State trajectory under the policy</h2>
          <p className="sub">
            The input signal (digits carry their value; words carry 1; punctuation 0) flows
            through the selective recurrence.
          </p>
          <Plot
            height={190}
            series={[
              { points: scan.ys, color: '#22d3ee', label: 'output y(t)' },
              { points: scan.hs, color: '#34d399', label: 'state h(t)', dash: true },
            ]}
            xLabel="token position"
            caption="state trajectory under selective policy"
          />
          <p>
            {ablate < 0.5
              ? <Pill tone="ok">digits persist, noise flushed</Pill>
              : <Pill tone="bad">selectivity collapsed — memory smears</Pill>}
            <Pill>M4 lab · workbook L3</Pill>
          </p>
        </div>
      </div>
    </div>
  )
}
