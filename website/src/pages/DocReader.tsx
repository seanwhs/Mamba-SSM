/**
 * DocReader.tsx — shared online reader with TOC sidebar, rigor filtering,
 * prev/next navigation, and print support. Used for the main book, workbook,
 * student guide, and every tutorial part.
 */
import { useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { docById, fetchDoc, splitSections } from '../lib/content'
import { MarkdownView } from '../components/MarkdownView'
import { Button } from '../components/shadcn'

const COLLECTION_COPY: Record<string, string> = {
  book: 'Main Book — Mamba in Depth · Draft Edition',
  workbook: 'Companion Workbook — labs and answer keys · Draft Edition',
  guide: 'Student Guide — The SSM Deep-Dive Series',
  tutorial: 'Tutorial Series — building MambaLab',
}

export default function DocReader(props: { docId?: string; tutorialSlug?: boolean }) {
  const params = useParams()
  const location = useLocation()
  const docId = props.tutorialSlug ? params.slug ?? '' : props.docId ?? ''
  const meta = docById(docId)

  const [markdown, setMarkdown] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    if (!meta) return
    setMarkdown(null)
    setError(null)
    fetchDoc(meta)
      .then((md) => {
        if (alive) setMarkdown(md)
      })
      .catch((e) => {
        if (alive) setError(String(e))
      })
    return () => {
      alive = false
    }
  }, [meta])

  const sections = useMemo(() => (markdown ? splitSections(markdown) : []), [markdown])

  // deep-link: scroll to #anchor after load
  useEffect(() => {
    if (!markdown) return
    if (location.hash) {
      const el = document.getElementById(location.hash.slice(1))
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' })
        return
      }
    }
    window.scrollTo({ top: 0 })
  }, [markdown, location.hash])

  if (!meta) {
    return (
      <div className="py-16 text-center">
        <h1 className="text-2xl font-bold mb-3">Unknown document</h1>
        <p className="text-muted-foreground mb-4">
          No document with id <code>{docId}</code>. The tutorials index lists all parts.
        </p>
        <Link to="/tutorials">
          <Button>Go to tutorials</Button>
        </Link>
      </div>
    )
  }

  const idx = sections.findIndex((s) => `#${s.id}` === location.hash)

  return (
    <div className="grid gap-6 lg:grid-cols-[260px_1fr]">
      <aside className="lg:sticky lg:top-20 self-start no-print max-h-[calc(100vh-6rem)] overflow-y-auto">
        <div className="text-xs uppercase tracking-wide text-muted-foreground mb-2">
          {COLLECTION_COPY[meta.collection]}
        </div>
        <nav aria-label={`${meta.title} contents`} className="text-sm space-y-0.5">
          {sections.map((s) => (
            <a
              key={s.id}
              href={`#${s.id}`}
              onClick={(e) => {
                e.preventDefault()
                document.getElementById(s.id)?.scrollIntoView({ behavior: 'smooth' })
                history.replaceState(null, '', `#${s.id}`)
              }}
              className="block px-2 py-1 rounded-md text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {s.title}
            </a>
          ))}
        </nav>
      </aside>
      <article className="min-w-0">
        <div className="flex items-center justify-between gap-3 mb-4 no-print">
          <h1 className="text-2xl font-bold">{meta.title}</h1>
          <Button variant="outline" size="sm" onClick={() => window.print()}>
            Print / PDF
          </Button>
        </div>
        {error && (
          <p role="alert" className="text-destructive">
            Could not load the document: {error}
          </p>
        )}
        {!markdown && !error && <p className="text-muted-foreground">Loading…</p>}
        {markdown && <MarkdownView markdown={markdown} />}
        {markdown && sections.length > 1 && (
          <div className="flex justify-between gap-3 mt-10 pt-4 border-t no-print">
            {idx > 0 ? (
              <a
                href={`#${sections[idx - 1].id}`}
                className="text-sm text-signal hover:underline"
                onClick={(e) => {
                  e.preventDefault()
                  document.getElementById(sections[idx - 1].id)?.scrollIntoView({ behavior: 'smooth' })
                }}
              >
                ← Previous section
              </a>
            ) : (
              <span />
            )}
            {idx >= 0 && idx < sections.length - 1 ? (
              <a
                href={`#${sections[idx + 1].id}`}
                className="text-sm text-signal hover:underline"
                onClick={(e) => {
                  e.preventDefault()
                  document.getElementById(sections[idx + 1].id)?.scrollIntoView({ behavior: 'smooth' })
                }}
              >
                Next section →
              </a>
            ) : (
              <span />
            )}
          </div>
        )}
      </article>
    </div>
  )
}
