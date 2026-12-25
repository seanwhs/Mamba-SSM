/**
 * Worksheets.tsx — print-styled worksheets from the problem bank, plus JSON/CSV
 * bank export. Print CSS hides chrome and lays problems out with answer space.
 */
import { useMemo, useState } from 'react'
import { Button, Badge } from '../components/shadcn'
import { PROBLEM_BANK, bankToCsv, bankToJson, problemsByModule } from '../lib/problemBank'
import { recordSelfCheck } from '../lib/tracker-core'

const MODULES = [
  ['all', 'All modules'],
  ['m1', 'M1 · The Quadratic Wall'],
  ['m2', 'M2 · State Space Foundations'],
  ['m3', 'M3 · The Duality Principle'],
  ['m4', 'M4 · Mamba: Selectivity'],
  ['m5', 'M5 · Mamba-2 & SSD'],
  ['m6', 'M6 · Mamba-3 Mechanics'],
  ['m7', 'M7 · Training & Evaluation'],
  ['m8', 'M8 · Hybrids & Deployment'],
] as const

export default function Worksheets() {
  const [moduleFilter, setModuleFilter] = useState<string>('all')
  const [revealed, setRevealed] = useState<Record<string, boolean>>({})

  const problems = useMemo(
    () => (moduleFilter === 'all' ? PROBLEM_BANK : problemsByModule(moduleFilter)),
    [moduleFilter],
  )

  function download(content: string, filename: string, mime: string) {
    const blob = new Blob([content], { type: mime })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = filename
    a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 no-print">
        <div>
          <h1 className="text-2xl font-bold">Worksheets & problem bank</h1>
          <p className="text-sm text-muted-foreground mt-1">
            {PROBLEM_BANK.length} problems across 8 modules. Print for classroom use — every
            question includes workspace and a reveal-able worked answer.
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => window.print()}>
            Print worksheet
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => download(bankToJson(), 'ssm-academy-problem-bank.json', 'application/json')}
          >
            Export bank (JSON)
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => download(bankToCsv(), 'ssm-academy-problem-bank.csv', 'text/csv')}
          >
            Export bank (CSV)
          </Button>
        </div>
      </div>

      <div className="flex gap-2 flex-wrap no-print">
        {MODULES.map(([id, label]) => (
          <button
            key={id}
            aria-pressed={moduleFilter === id}
            onClick={() => setModuleFilter(id)}
            className={`px-2.5 py-1 rounded-md text-xs font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
              moduleFilter === id ? 'bg-primary text-primary-foreground' : 'border text-muted-foreground hover:bg-accent'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <ol className="space-y-6">
        {problems.map((p, i) => (
          <li key={p.id} className="border rounded-xl p-5">
            <div className="flex items-center gap-2 mb-2 no-print">
              <Badge className="border-signal text-signal">{p.module.toUpperCase()}</Badge>
              <Badge>{p.type}</Badge>
              <Badge>{'★'.repeat(p.difficulty)}</Badge>
            </div>
            <p className="font-medium">
              {i + 1}. {p.prompt}
            </p>
            {p.choices && (
              <ul className="mt-2 space-y-1">
                {p.choices.map((c, ci) => (
                  <li key={ci} className="text-sm">
                    {'ABCD'[ci]}. {c}
                  </li>
                ))}
              </ul>
            )}
            <div className="mt-4 h-16 border-b border-dashed" aria-hidden="true" />
            {p.type === 'diagram' && (
              <div className="mt-2 h-40 border border-dashed rounded-lg" aria-hidden="true" />
            )}
            <div className="mt-3 no-print">
              {revealed[p.id] ? (
                <div className="rounded-lg border bg-card p-3 text-sm">
                  <p>
                    <strong>Answer:</strong> {p.answer}
                  </p>
                  <p className="text-muted-foreground mt-1">
                    <strong>Worked solution:</strong> {p.solution}
                  </p>
                </div>
              ) : (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setRevealed((r) => ({ ...r, [p.id]: true }))
                    try {
                      recordSelfCheck(localStorage, p.id, true)
                    } catch {
                      /* storage unavailable */
                    }
                  }}
                >
                  Reveal answer (records a self-check)
                </Button>
              )}
            </div>
            <div className="hidden print-only mt-2 text-xs">
              Answer: {p.answer} — {p.solution}
            </div>
          </li>
        ))}
      </ol>
      <p className="text-xs text-muted-foreground no-print">
        Teachers: the printed page hides buttons and shows an answer strip per question (fold
        or trim as needed). The bank exports round-trip through the Library's manifest import.
      </p>
    </div>
  )
}
