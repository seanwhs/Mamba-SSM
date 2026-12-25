/**
 * rigor.tsx — the persisted rigor mode (author once, filter at render).
 * Applied / Simulation shows core + labs; Standard adds the deeper asides;
 * Deep-Dive / Formal reveals everything, including formal derivations.
 */
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'

export type RigorMode = 'applied' | 'standard' | 'deep'

const RIGOR_KEY = 'ssm-academy/rigor/v1'

const RigorContext = createContext<{
  rigor: RigorMode
  setRigor: (m: RigorMode) => void
}>({ rigor: 'applied', setRigor: () => {} })

export function RigorProvider({ children }: { children: ReactNode }) {
  const [rigor, setRigorState] = useState<RigorMode>('applied')
  useEffect(() => {
    try {
      const saved = localStorage.getItem(RIGOR_KEY)
      if (saved === 'applied' || saved === 'standard' || saved === 'deep') setRigorState(saved)
    } catch {
      /* private mode — default applies */
    }
  }, [])
  const setRigor = (m: RigorMode) => {
    setRigorState(m)
    try {
      localStorage.setItem(RIGOR_KEY, m)
    } catch {
      /* non-persistent fallback */
    }
  }
  return <RigorContext.Provider value={{ rigor, setRigor }}>{children}</RigorContext.Provider>
}

export function useRigor() {
  return useContext(RigorContext)
}

const MODES: Array<{ id: RigorMode; label: string; hint: string }> = [
  { id: 'applied', label: 'Applied', hint: 'Core concepts, labs, and hands-on steps' },
  { id: 'standard', label: 'Standard', hint: 'Adds analytical asides and worked derivations' },
  { id: 'deep', label: 'Deep-Dive', hint: 'Everything, including formal notes' },
]

export function RigorToggle() {
  const { rigor, setRigor } = useRigor()
  return (
    <div className="flex items-center gap-1" role="group" aria-label="Rigor mode">
      {MODES.map((m) => (
        <button
          key={m.id}
          title={m.hint}
          aria-pressed={rigor === m.id}
          onClick={() => setRigor(m.id)}
          className={`px-2 py-1 rounded-md text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
            rigor === m.id
              ? 'bg-primary text-primary-foreground'
              : 'text-muted-foreground hover:bg-accent hover:text-accent-foreground'
          }`}
        >
          {m.label}
        </button>
      ))}
    </div>
  )
}
