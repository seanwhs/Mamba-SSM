/**
 * content.ts — registry and loader for the online-readable corpus.
 * Markdown sources live in public/content/ (books, tutorials, guides) and are
 * the SAME files that generate the print documents.
 */
import { marked } from 'marked'
import { highlight, escapeHtml } from './highlight'

export type Collection = 'book' | 'workbook' | 'tutorial' | 'guide'

export interface DocMeta {
  id: string
  title: string
  collection: Collection
  path: string // relative to base, e.g. content/books/main-book.md
  description: string
  module?: string // e.g. 'm4'
}

const TUTORIAL_PARTS: Array<[string, string, string]> = [
  ['part-00-introduction', 'Part 0 — Orientation & Workspace Setup', 'Outcomes, audience, architecture, roadmap, environment'],
  ['part-01-core-math', 'Part 1 — The Numeric Core', 'Discretization, kernels, scans: the first tested code'],
  ['part-02-duality-lab', 'Part 2 — The Duality Lab', 'Convolution vs scan UI, timing, chunked SSD'],
  ['part-03-selectivity', 'Part 3 — The Selectivity Playground', 'Input-dependent Δ and ablation'],
  ['part-04-ssd-chunks', 'Part 4 — SSD Chunk Visualizer', 'Semiseparable masks and chunk invariance'],
  ['part-05-mamba3-mechanics', 'Part 5 — Mamba-3 Mechanics', 'Trapezoid, RoPE trick, MIMO arithmetic intensity'],
  ['part-06-training-toy-models', 'Part 6 — Training the Toy Models', 'NumPy trainer, gradient checks, weight export'],
  ['part-07-embed-and-deploy', 'Part 7 — Embedding & Deploying', 'Iframe sandbox, Pages workflow, checks'],
]

const TUTORIALS: DocMeta[] = TUTORIAL_PARTS.map(([slug, title, description]) => ({
  id: slug,
  title,
  collection: 'tutorial' as Collection,
  path: `content/tutorials/${slug}.md`,
  description,
  module: slug,
}))

export const DOCS: DocMeta[] = [
  {
    id: 'main-book',
    title: 'Mamba in Depth (Main Book)',
    collection: 'book',
    path: 'content/books/main-book.md',
    description: 'The full instructional text: from the quadratic wall to Mamba-3 and production hybrids.',
  },
  {
    id: 'companion-workbook',
    title: 'The Mamba Workbook',
    collection: 'workbook',
    path: 'content/books/companion-workbook.md',
    description: 'Labs, exercises, debugging challenges, and complete answer keys.',
  },
  {
    id: 'student-guide',
    title: 'Student Guide',
    collection: 'guide',
    path: 'content/guides/student-guide.md',
    description: 'Prep checklists, module summaries, note-taking prompts, self-assessment, action plan.',
  },
  ...TUTORIALS,
]

export function docById(id: string): DocMeta | undefined {
  return DOCS.find((d) => d.id === id)
}

const docCache = new Map<string, string>()

/** Fetch (and cache) a markdown document by meta. */
export async function fetchDoc(meta: DocMeta): Promise<string> {
  const cached = docCache.get(meta.path)
  if (cached) return cached
  const res = await fetch(meta.path)
  if (!res.ok) throw new Error(`failed to load ${meta.path} (HTTP ${res.status})`)
  const text = await res.text()
  docCache.set(meta.path, text)
  return text
}

export interface Section {
  id: string
  title: string
  body: string // markdown
}

/** Split markdown into H2 sections; keeps front matter and pre-H2 content as the intro. */
export function splitSections(md: string): Section[] {
  const lines = md.split('\n')
  const sections: Section[] = []
  let current: Section | null = null
  let buffer: string[] = []
  for (const line of lines) {
    const m = /^## (?!#)\s+(.*)$/.exec(line)
    if (m) {
      if (current) {
        current.body = buffer.join('\n')
        sections.push(current)
      }
      const title = m[1].trim()
      current = { id: slugify(title), title, body: '' }
      buffer = []
    } else {
      buffer.push(line)
    }
  }
  if (current) {
    current.body = buffer.join('\n')
    sections.push(current)
  } else if (buffer.length) {
    sections.push({ id: 'intro', title: 'Overview', body: buffer.join('\n') })
  }
  return sections
}

export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/\s+/g, '-')
    .slice(0, 64)
}

// --- markdown → HTML with course conventions ------------------------------

marked.use({
  gfm: true,
  breaks: false,
})

interface RenderOpts {
  rigor: 'applied' | 'standard' | 'deep'
}

function renderInlineMarked(md: string): string {
  return marked.parse(md, { async: false }) as string
}

/**
 * Handle the course conventions:
 *   :::rigor{level=deep} ... :::      → rigor-filtered boxes
 *   :::keyconcept{title="..."} ...    → Key Concept box
 *   :::fourq what="..." why="..." ... → Four-Question Framework panel
 *   :::lab{id="..." title="..."} ...  → Pitfall Trap Lab callout
 * Plus syntax-highlighted code and heading anchors.
 */
export function renderMarkdown(md: string, opts: RenderOpts): string {
  const out: string[] = []
  const lines = md.split('\n')
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    const open = /^:::(\w+)(?:\{([^}]*)\})?\s*$/.exec(line.trim())
    if (open) {
      const kind = open[1]
      const attrs: Record<string, string> = open[2] ? parseAttrs(open[2]) : {}
      // find matching closing :::
      let depth = 1
      let j = i + 1
      const inner: string[] = []
      while (j < lines.length) {
        const t = lines[j].trim()
        if (/^:::\w+/.test(t) && t !== ':::') depth++
        else if (t === ':::') {
          depth--
          if (depth === 0) break
        }
        inner.push(lines[j])
        j++
      }
      let innerText = inner.join('\n')
      // block convention: attribute lines may live inside the block (key="value")
      if (!Object.keys(attrs).length) {
        const rest: string[] = []
        for (const ln of inner) {
          const m = /^\s*(\w+)="(.*)"\s*$/.exec(ln)
          if (m) attrs[m[1]] = m[2]
          else rest.push(ln)
        }
        innerText = rest.join('\n')
      }
      out.push(renderBlock(kind, attrs, innerText, opts))
      i = j + 1
      continue
    }
    out.push(line)
    i++
  }
  let html = renderInlineMarked(out.join('\n'))
  html = addHeadingAnchors(html)
  return html
}

function renderBlock(kind: string, attrs: Record<string, string>, inner: string, opts: RenderOpts): string {
  const body = renderMarkdown(inner, opts)
  switch (kind) {
    case 'rigor': {
      const level = (attrs.level || 'applied') as RenderOpts['rigor']
      const order = { applied: 0, standard: 1, deep: 2 } as const
      if (order[level] > order[opts.rigor]) return ''
      const labels = { applied: 'Applied', standard: 'Standard depth', deep: 'Deep-dive' }
      return `<div class="rigor-box rigor-${level}"><span class="rigor-tag">${labels[level]}</span>${body}</div>`
    }
    case 'keyconcept':
      return `<div class="keyconcept"><div class="kc-title">🔑 Key Concept — ${escapeHtml(attrs.title || '')}</div>${body}</div>`
    case 'lab':
      return `<div class="lab-box" id="lab-${escapeHtml(attrs.id || '')}"><div class="lab-title">🪤 Pitfall Trap Lab — ${escapeHtml(attrs.title || '')}</div>${body}</div>`
    case 'fourq':
      return `<div class="fourq"><div class="kc-title">The Four-Question Framework</div>
<table class="fourq-table">
<tr><th>What is it?</th><td>${renderInlineMarked(attrs.what || '')}</td></tr>
<tr><th>Why does it matter?</th><td>${renderInlineMarked(attrs.why || '')}</td></tr>
<tr><th>When to use it (and when not)?</th><td>${renderInlineMarked(attrs.when || '')}</td></tr>
<tr><th>How does it work in practice?</th><td>${renderInlineMarked(attrs.how || '')}</td></tr>
</table></div>`
    default:
      return body
  }
}

function parseAttrs(s: string): Record<string, string> {
  const out: Record<string, string> = {}
  const re = /(\w+)=([^\s"]+|"[^"]*")/g
  let m: RegExpExecArray | null
  while ((m = re.exec(s))) {
    out[m[1]] = m[2].replace(/^"|"$/g, '')
  }
  return out
}

function addHeadingAnchors(html: string): string {
  return html.replace(/<h([23])>([\s\S]*?)<\/h\1>/g, (_m, depth, inner) => {
    const text = inner.replace(/<[^>]+>/g, '')
    const id = slugify(text)
    return `<h${depth} id="${id}"><a class="anchor" href="#${id}" aria-label="link to this section">§</a>${inner}</h${depth}>`
  })
}

// syntax highlighting via marked renderer
const renderer = {
  code(token: { text?: string; lang?: string }) {
    const lang = (token.lang || '').split(/\s/)[0]
    return `<pre class="codeblock" data-lang="${escapeHtml(lang || 'text')}"><code>${highlight(token.text ?? '', lang)}</code></pre>`
  },
}
marked.use({ renderer })

// --- search ---------------------------------------------------------------

export interface SearchEntry {
  docId: string
  docTitle: string
  heading: string
  anchor: string
  text: string
}

const searchIndex: SearchEntry[] = []
let indexPromise: Promise<void> | null = null

/** Build the search index across all readable docs (idempotent). */
export async function ensureSearchIndex(): Promise<void> {
  if (indexPromise) return indexPromise
  indexPromise = (async () => {
    for (const meta of DOCS) {
      try {
        const md = await fetchDoc(meta)
        const sections = splitSections(md)
        for (const sec of sections) {
          const text = stripMd(sec.body)
          if (text.trim()) {
            searchIndex.push({
              docId: meta.id,
              docTitle: meta.title,
              heading: sec.title,
              anchor: sec.id,
              text,
            })
          }
        }
      } catch {
        // a missing document must not break search for the others
      }
    }
  })()
  return indexPromise
}

function stripMd(md: string): string {
  return md
    .replace(/:::\w+\{[^}]*\}/g, ' ')
    .replace(/:::/g, ' ')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`[^`]*`/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[#>*_~|-]+/g, ' ')
    .replace(/\s+/g, ' ')
}

export async function search(query: string, limit = 30): Promise<SearchEntry[]> {
  await ensureSearchIndex()
  const q = query.toLowerCase().trim()
  if (!q) return []
  const terms = q.split(/\s+/)
  const scored: Array<{ e: SearchEntry; score: number }> = []
  for (const e of searchIndex) {
    const hay = `${e.heading} ${e.text}`.toLowerCase()
    let score = 0
    for (const t of terms) {
      const idx = hay.indexOf(t)
      if (idx === -1) {
        score = -1
        break
      }
      score += idx < 200 ? 2 : 1
    }
    if (score > 0) scored.push({ e, score })
  }
  return scored
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((s) => s.e)
}
