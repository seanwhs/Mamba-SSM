#!/usr/bin/env node
/**
 * license-audit.mjs — FOSS license audit. Reads both package-lock.json files and
 * asserts every locked package's license field is in the allow-list.
 * Pass condition: zero violations printed; exit 0.
 */
import { readFileSync } from 'node:fs'

const ALLOW = new Set([
  'MIT', 'MIT*', '(MIT OR Apache-2.0)', '(MIT OR GPL-3.0-or-later)', 'MIT OR Apache-2.0',
  'Apache-2.0', 'Apache-2.0*', '(Apache-2.0 OR MIT)', '(Apache-2.0 OR MPL-2.0)',
  'ISC', 'BSD-2-Clause', 'BSD-3-Clause', 'BSD-3-Clause*', '0BSD',
  '(MIT AND Apache-2.0)', '(MIT AND CC-BY-4.0)', '(MIT OR CC0-1.0)',
  '(WTFPL OR MIT)', 'CC-BY-4.0', 'CC0-1.0', 'Python-2.0', 'MPL-2.0',
  '(MIT OR Apache-2.0 OR GPL-2.0-or-later)', '(BSD-2-Clause OR MIT OR Apache-2.0)',
  '(MIT AND BSD-3-Clause)', '(MIT AND Zlib)', '(Unlicense OR MIT)', 'Unlicense',
  '(MIT OR WTFPL)', '(MIT AND MIT)', 'BlueOak-1.0.0', '(MIT OR BSD-3-Clause)',
])
// Packages whose lockfile entry lacks a license field; verified from their LICENSE file.
const VERIFIED = { 'node_modules/webgl-constants@1.1.1': 'MIT' }
const violations = []
for (const lockPath of process.argv.slice(2)) {
  const lock = JSON.parse(readFileSync(lockPath, 'utf8'))
  const root = lockPath.includes('app') ? 'app' : 'website'
  for (const [path, meta] of Object.entries(lock.packages || {})) {
    if (!path.startsWith('node_modules/') || meta.dev) continue
    const lic = String(meta.license || VERIFIED[`${path}@${meta.version}`] || 'UNKNOWN')
    const ok = lic.split(' OR ').some((l) => ALLOW.has(l.trim())) || ALLOW.has(lic.trim())
    if (!ok) violations.push(`${root}: ${path} → ${lic}`)
  }
}
if (violations.length) {
  console.error('License violations:')
  for (const v of violations) console.error('  ' + v)
  process.exit(1)
}
console.log('license audit: all locked runtime dependencies allow-listed')
