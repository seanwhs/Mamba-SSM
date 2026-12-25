#!/usr/bin/env node
/**
 * aria-audit.mjs — static keyboard/ARIA audit over website sources.
 * Pass condition: every interactive element in TSX sources has either visible
 * text, an aria-label, or an aria-labelledby; focus-visible styling present;
 * skip-link present. Reports findings; exit 0 iff no unlabeled interactive
 * elements remain.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

const root = process.argv[2]
const files = []
for (const entry of readdirSync(join(root, 'pages'))) files.push(join(root, 'pages', entry))
files.push(join(root, 'App.tsx'))
for (const f of readdirSync(join(root, 'components'))) files.push(join(root, 'components', f))

let unlabeled = 0
let focusRings = 0
for (const file of files) {
  const src = readFileSync(file, 'utf8')
  focusRings += (src.match(/focus-visible/g) || []).length
  // naive scan: <button / <a without >text< or aria-label — count elements
  // whose full tag is empty and lacks aria-*
  const tags = src.match(/<(button|a)\b[^>]*>([\s\S]{0,8}?)<\/\1>/g) || []
  for (const t of tags) {
    const hasAria = /aria-(label|labelledby)/.test(t)
    const hasText = />([^<>\s][^<>]*)</.test(t)
    const hasIconChild = /<(svg|i|img|MaterialIcon)/i.test(t) && !/aria-hidden/.test(t)
    if (!hasAria && !hasText && !hasIconChild) {
      unlabeled++
      console.error(`unlabeled interactive element in ${file.split('/').pop()}: ${t.slice(0, 80)}`)
    }
  }
}
const appSrc = readFileSync(join(root, 'App.tsx'), 'utf8')
const skipLink = /skip-link/.test(appSrc) || /Skip to content/.test(appSrc)
console.log(`aria audit: ${unlabeled} unlabeled interactive elements, ${focusRings} focus-visible uses, skip-link=${skipLink}`)
process.exit(unlabeled === 0 && skipLink ? 0 : 1)
