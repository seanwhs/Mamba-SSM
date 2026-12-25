/**
 * App.tsx — portal shell: header navigation, global search, footer, and routes.
 */
import { useEffect, useRef, useState, lazy, Suspense } from 'react'
import { Link, NavLink, Route, Routes, useNavigate } from 'react-router-dom'
import { DOCS, search, type SearchEntry } from './lib/content'
import { RigorToggle } from './lib/rigor'
import { markVisit, load, summary } from './lib/tracker-core'
import { Button, Input, Badge } from './components/shadcn'
import Home from './pages/Home'
import DocReader from './pages/DocReader'
import Tutorials from './pages/Tutorials'
import LiveDemo from './pages/LiveDemo'
import Library from './pages/Library'
import Progress from './pages/Progress'
import Worksheets from './pages/Worksheets'
import About from './pages/About'

// The 3D game (three.js + R3F + drei ≈ 1 MB minified) is loaded only when the
// learner opens the Game route — the main bundle stays lean for reading.
const Game = lazy(() => import('./pages/Game'))

const NAV = [
  { to: '/book', label: 'Main Book' },
  { to: '/workbook', label: 'Workbook' },
  { to: '/tutorials', label: 'Tutorials' },
  { to: '/live-demo', label: 'MambaLab' },
  { to: '/game', label: 'Game' },
  { to: '/library', label: 'Library' },
  { to: '/progress', label: 'Progress' },
  { to: '/worksheets', label: 'Worksheets' },
  { to: '/about', label: 'About' },
]

function SearchDialog(props: { open: boolean; onClose: () => void }) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<SearchEntry[]>([])
  const navigate = useNavigate()
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (props.open) inputRef.current?.focus()
  }, [props.open])

  useEffect(() => {
    let alive = true
    const t = setTimeout(() => {
      search(query).then((r) => {
        if (alive) setResults(r)
      })
    }, 120)
    return () => {
      alive = false
      clearTimeout(t)
    }
  }, [query])

  if (!props.open) return null
  return (
    <div
      className="fixed inset-0 bg-black/60 flex items-start justify-center pt-24 z-50 no-print"
      onClick={props.onClose}
      role="presentation"
    >
      <div
        className="w-[min(640px,92vw)] rounded-xl border bg-card shadow-xl"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Search the course"
      >
        <div className="p-3 border-b">
          <Input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search books, tutorials, guides…"
            aria-label="Search query"
          />
        </div>
        <ul className="max-h-[50vh] overflow-y-auto p-2">
          {query && results.length === 0 && (
            <li className="px-3 py-4 text-sm text-muted-foreground">No matches. Try a shorter term.</li>
          )}
          {results.map((r, i) => (
            <li key={`${r.docId}-${r.anchor}-${i}`}>
              <button
                className="w-full text-left px-3 py-2 rounded-md hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring result-hit"
                onClick={() => {
                  props.onClose()
                  const route =
                    r.docId === 'main-book'
                      ? `/book#${r.anchor}`
                      : r.docId === 'companion-workbook'
                        ? `/workbook#${r.anchor}`
                        : r.docId === 'student-guide'
                          ? `/student-guide#${r.anchor}`
                          : `/tutorials/${r.docId}#${r.anchor}`
                  navigate(route)
                }}
              >
                <div className="text-sm font-medium">
                  {r.docTitle} <span className="text-muted-foreground">· {r.heading}</span>
                </div>
                <div className="text-xs text-muted-foreground line-clamp-2">
                  {r.text.slice(0, 180)}…
                </div>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

export default function App() {
  const [searchOpen, setSearchOpen] = useState(false)
  const [mastery, setMastery] = useState<{ labsDone: number; labsTotal: number; visitedCount: number }>({
    labsDone: 0,
    labsTotal: 0,
    visitedCount: 0,
  })

  useEffect(() => {
    try {
      markVisit(localStorage, window.location.pathname)
    } catch {
      /* storage unavailable */
    }
    try {
      const s = summary(load(localStorage)) as unknown as {
        labsDone: number
        labsTotal: number
        visitedCount: number
      }
      setMastery({ labsDone: s.labsDone, labsTotal: s.labsTotal, visitedCount: s.visitedCount })
    } catch {
      /* defaults apply */
    }
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearchOpen((v) => !v)
      }
      if (e.key === 'Escape') setSearchOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b bg-background/90 backdrop-blur no-print">
        <div className="mx-auto max-w-7xl px-4">
          <div className="flex h-14 items-center gap-3 flex-wrap">
            <Link to="/" className="font-bold text-signal mr-2 whitespace-nowrap">
              Mamba in Depth
            </Link>
            <span className="hidden md:inline text-xs text-muted-foreground">The SSM Deep-Dive Series · Draft Edition</span>
            <nav aria-label="Primary" className="flex items-center gap-1 overflow-x-auto flex-nowrap">
              {NAV.map((n) => (
                <NavLink
                  key={n.to}
                  to={n.to}
                  className={({ isActive }) =>
                    `px-2.5 py-1.5 rounded-md text-sm whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                      isActive ? 'bg-secondary text-signal font-medium' : 'text-muted-foreground hover:bg-accent hover:text-foreground'
                    }`
                  }
                >
                  {n.label}
                </NavLink>
              ))}
            </nav>
            <div className="ml-auto flex items-center gap-2">
              <Badge className="border-ambery text-ambery hidden lg:inline-flex">
                {mastery.labsDone}/{mastery.labsTotal || 8} labs · {mastery.visitedCount} pages
              </Badge>
              <RigorToggle />
              <Button variant="outline" size="sm" onClick={() => setSearchOpen(true)} aria-keyshortcuts="Control+K Meta+K">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <circle cx="11" cy="11" r="7" />
                  <path d="m21 21-4.3-4.3" />
                </svg>
                Search
              </Button>
            </div>
          </div>
        </div>
      </header>

      <main id="main" className="flex-1 mx-auto w-full max-w-7xl px-4 py-6">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/book" element={<DocReader docId="main-book" />} />
          <Route path="/workbook" element={<DocReader docId="companion-workbook" />} />
          <Route path="/student-guide" element={<DocReader docId="student-guide" />} />
          <Route path="/tutorials" element={<Tutorials />} />
          <Route path="/tutorials/:slug" element={<DocReader docId="" tutorialSlug />} />
          <Route path="/live-demo" element={<LiveDemo />} />
          <Route
            path="/game"
            element={
              <Suspense fallback={<p className="text-muted-foreground">Loading the 3D engine…</p>}>
                <Game />
              </Suspense>
            }
          />
          <Route path="/library" element={<Library />} />
          <Route path="/progress" element={<Progress />} />
          <Route path="/worksheets" element={<Worksheets />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>

      <footer className="border-t no-print">
        <div className="mx-auto max-w-7xl px-4 py-6 text-sm text-muted-foreground flex flex-wrap gap-x-6 gap-y-2 justify-between">
          <span>
            Mamba in Depth — The SSM Deep-Dive Series · Draft Edition · Sean Wong · MIT / CC BY-SA 4.0
          </span>
          <span>
            FOSS only · runs entirely in your browser · progress stays in localStorage
          </span>
        </div>
      </footer>

      <SearchDialog open={searchOpen} onClose={() => setSearchOpen(false)} />
    </div>
  )
}

function NotFound() {
  return (
    <div className="py-20 text-center">
      <h1 className="text-3xl font-bold mb-3">Page not found</h1>
      <p className="text-muted-foreground mb-6">That route has no state. Head back home.</p>
      <Button onClick={() => (window.location.href = import.meta.env.BASE_URL)}>Go home</Button>
    </div>
  )
}
