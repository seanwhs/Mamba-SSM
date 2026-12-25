/**
 * App.tsx — MambaLab shell: tab navigation across the six interactive labs.
 * Tabs map 1:1 to curriculum modules (M2..M6) and workbook labs.
 */
import { useEffect, useState } from 'react'
import DiscretizationStudio from './tabs/DiscretizationStudio'
import DualityLab from './tabs/DualityLab'
import SelectivityPlayground from './tabs/SelectivityPlayground'
import ChunkVisualizer from './tabs/ChunkVisualizer'
import MechanicsTab from './tabs/MechanicsTab'
import RecallArena from './tabs/RecallArena'

const TABS = [
  { id: 'discretization', label: 'Discretization Studio', el: DiscretizationStudio },
  { id: 'duality', label: 'Duality Lab', el: DualityLab },
  { id: 'selectivity', label: 'Selectivity Playground', el: SelectivityPlayground },
  { id: 'chunks', label: 'SSD Chunk Visualizer', el: ChunkVisualizer },
  { id: 'mechanics', label: 'Mamba-3 Mechanics', el: MechanicsTab },
  { id: 'arena', label: 'Recall Arena', el: RecallArena },
] as const

type TabId = (typeof TABS)[number]['id']

export default function App() {
  const [tab, setTab] = useState<TabId>('discretization')

  // The portal (parent page) can reset sandbox state via postMessage.
  useEffect(() => {
    function onMessage(e: MessageEvent) {
      if (e.data && e.data.type === 'ssm-academy:reset') {
        try {
          localStorage.removeItem('mamabalab/state/v1')
        } catch {
          /* storage unavailable — nothing to reset */
        }
        window.location.reload()
      }
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [])

  const Active = TABS.find((t) => t.id === tab)!.el

  return (
    <>
      <header className="mlb-top">
        <div className="mlb-brand">
          <h1>MambaLab</h1>
          <span className="tagline">Touch the math behind Mamba — The SSM Deep-Dive Series</span>
        </div>
        <nav className="mlb-tabs" role="tablist" aria-label="MambaLab sections">
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={t.id === tab}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="mlb-main" role="tabpanel">
        <Active />
      </main>
      <footer className="mlb-foot">
        <span>
          MambaLab is the reference application of <strong>Mamba in Depth</strong> (Draft Edition) —
          all numerics are illustrative modeling on synthetic data.
        </span>
        <span>FOSS · MIT / CC BY-SA 4.0</span>
      </footer>
    </>
  )
}
