/**
 * Progress.tsx — the local mastery tracker dashboard. localStorage only:
 * visited pages, lab completions, self-check accuracy, game scores; with
 * export / import / reset. Nothing ever leaves the browser.
 */
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Button, Card, CardHeader, CardTitle, CardContent } from '../components/shadcn'
import {
  load,
  exportJson,
  importJson,
  reset,
  summary,
} from '../lib/tracker-core'

type ProgressData = ReturnType<typeof load>
type Summary = ReturnType<typeof summary>

const LAB_CATALOG: Array<[string, string]> = [
  ['lab-l1-discretization', 'L1 · Discretization Studio exploration'],
  ['lab-l2-duality', 'L2 · Conv vs scan equivalence check'],
  ['lab-l3-selectivity', 'L3 · Break selectivity (ablation study)'],
  ['lab-l4-ssd-shapes', 'L4 · SSD chunk shapes worksheet'],
  ['lab-l5-toy-training', 'L5 · Train the toy recall model'],
  ['lab-l6-benchmark', 'L6 · Browser benchmark mini-report'],
  ['lab-l7-architecture', 'L7 · Architecture worksheet (blank diagram)'],
  ['lab-l8-production', 'L8 · Production checklist audit'],
  ['game-stateflow-defender', 'Game · Stateflow Defender (5 rounds)'],
]

export default function Progress() {
  const [data, setData] = useState<ProgressData | null>(null)
  const [stats, setStats] = useState<Summary | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const importRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    try {
      const d = load(localStorage)
      setData(d)
      setStats(summary(d))
    } catch {
      setNotice('Local storage is unavailable in this browser context.')
    }
  }, [])

  function refresh() {
    const d = load(localStorage)
    setData(d)
    setStats(summary(d))
  }

  function doExport() {
    if (!data) return
    const blob = new Blob([exportJson(data)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `ssm-academy-progress-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(a.href)
    setNotice('Progress exported as JSON.')
  }

  async function doImport(file: File) {
    try {
      const text = await file.text()
      const parsed = importJson(text)
      localStorage.setItem('ssm-academy/progress/v1', JSON.stringify(parsed))
      setNotice('Progress imported.')
      refresh()
    } catch (e) {
      setNotice(`Import failed: ${String(e)}`)
    }
  }

  function doReset() {
    reset(localStorage)
    refresh()
    setNotice('Progress reset. A fresh state waits for you.')
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Your mastery tracker</h1>
          <p className="text-sm text-muted-foreground mt-1">
            Stored only in this browser's <code>localStorage</code> (key{' '}
            <code>ssm-academy/progress/v1</code>). Export before switching devices; nothing is
            transmitted anywhere.
          </p>
        </div>
        <div className="flex gap-2 no-print">
          <Button variant="outline" size="sm" onClick={doExport}>
            Export JSON
          </Button>
          <input
            ref={importRef}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) doImport(f)
            }}
            aria-hidden="true"
            tabIndex={-1}
          />
          <Button variant="outline" size="sm" onClick={() => importRef.current?.click()}>
            Import JSON
          </Button>
          <Button variant="ghost" size="sm" onClick={doReset}>
            Reset
          </Button>
        </div>
      </div>
      {notice && <p className="text-sm text-signal">{notice}</p>}

      {stats && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Pages visited" value={String(stats.visitedCount)} />
          <Stat label="Labs completed" value={`${stats.labsDone}/${stats.labsTotal || 0}`} />
          <Stat
            label="Self-check accuracy"
            value={stats.accuracy == null ? '—' : `${Math.round(stats.accuracy * 100)}% (${stats.checksCorrect}/${stats.checksTotal})`}
          />
          <Stat label="Game high score" value={`${stats.highScore} · ${stats.rounds} rounds`} />
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Lab checklist</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="space-y-1.5 text-sm">
              {LAB_CATALOG.map(([id, label]) => {
                const done = Boolean((data?.labs as Record<string, { done: boolean }> | undefined)?.[id]?.done)
                return (
                  <li key={id} className="flex items-center gap-2">
                    <span aria-hidden>{done ? '✅' : '⬜'}</span>
                    <span className={done ? '' : 'text-muted-foreground'}>{label}</span>
                  </li>
                )
              })}
            </ul>
            <p className="text-xs text-muted-foreground mt-3">
              Labs self-report when you complete the matching MambaLab tab interaction or
              finish the game series; the workbook tells you which is which.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Recently visited</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="text-sm space-y-1">
              {Object.entries((data?.visited as Record<string, string>) || {})
                .sort((a, b) => b[1].localeCompare(a[1]))
                .slice(0, 10)
                .map(([route, ts]) => (
                  <li key={route} className="flex justify-between gap-3">
                    <code className="text-signal">{route}</code>
                    <span className="text-muted-foreground text-xs">
                      {new Date(ts).toLocaleString()}
                    </span>
                  </li>
                ))}
              {(!data || Object.keys(data.visited || {}).length === 0) && (
                <li className="text-muted-foreground">No visits recorded yet.</li>
              )}
            </ul>
            <p className="text-xs text-muted-foreground mt-3">
              Next steps to raise mastery: work through the{' '}
              <Link className="text-signal" to="/workbook">
                Workbook labs
              </Link>
              , then verify with the{' '}
              <Link className="text-signal" to="/worksheets">
                printable worksheets
              </Link>
              .
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

function Stat(props: { label: string; value: string }) {
  return (
    <Card>
      <CardContent className="p-5">
        <div className="text-xs uppercase tracking-wide text-muted-foreground">{props.label}</div>
        <div className="text-2xl font-bold mt-1 text-signal">{props.value}</div>
      </CardContent>
    </Card>
  )
}
