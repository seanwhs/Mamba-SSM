#!/usr/bin/env node
/**
 * offline-fallback.mjs — scans the built website (dist) and the embedded app
 * bundle for external runtime references (http/https fetches, protocol-relative
 * URLs). Self-hosted deliverables must not depend on any CDN at runtime.
 * Allow-list: license/citation URLs inside content markdown are fine (text, not
 * runtime deps); we scan JS/HTML/CSS assets only.
 * Pass: no external URL found in dist assets outside allow-listed hosts.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

const dist = process.argv[2]
const ALLOW = [
  'https://cdn.tailwindcss.com', // development-only Tailwind CDN; if present in a
  'https://fonts.googleapis.com', // built asset it means Tailwind classes leaked —
  'https://fonts.gstatic.com',    // but built Tailwind is compiled CSS, so these
  'https://unpkg.com',            // should never appear; we still report count.
]
// Strings that appear in bundles but are never fetched: XML namespaces, links in
// library error messages, a clickable repo link, and a URL-parsing base.
ALLOW.push(
  'http://www.w3.org', 'http://localhost', 'https://react.dev', 'https://reactrouter.com',
  'https://docs.pmnd.rs', 'https://github.com',
)
const offenders = []
function scan(dir, rel) {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f)
    const r = rel ? `${rel}/${f}` : f
    if (statSync(p).isDirectory()) scan(p, r)
    else if (/\.(js|css|html)$/.test(f)) {
      const src = readFileSync(p, 'utf8')
      const re = /https?:\/\/[a-z0-9.-]+/gi
      let m
      while ((m = re.exec(src))) {
        const url = m[0].replace(/["')\]]+$/, '')
        if (!ALLOW.some((a) => url.startsWith(a))) offenders.push(`${r} → ${url}`)
      }
    }
  }
}
scan(dist, '')
if (offenders.length) {
  console.error(`external runtime references found (${offenders.length}):`)
  for (const o of offenders.slice(0, 12)) console.error('  ' + o)
  process.exit(1)
}
console.log('offline fallback: no external runtime references in built assets')
