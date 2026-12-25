#!/usr/bin/env node
/**
 * bundle-budget.mjs — gzip size budget over the built website dist.
 * Budgets: main JS chunk ≤ 400KB gzip, lazy game chunk ≤ 1MB gzip, CSS ≤ 40KB,
 * app embed bundle ≤ 300KB gzip. Pass: exit 0.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { gzipSync } from 'node:zlib'

const dist = process.argv[2]
const assets = join(dist, 'assets')
let mainGz = 0
let gameGz = 0
let cssGz = 0
for (const f of readdirSync(assets)) {
  const buf = readFileSync(join(assets, f))
  const gz = gzipSync(buf).length
  if (f.endsWith('.css')) cssGz = Math.max(cssGz, gz)
  else if (/Game/.test(f)) gameGz = Math.max(gameGz, gz)
  else if (f.endsWith('.js')) mainGz = Math.max(mainGz, gz)
}
let appGz = 0
try {
  const appAssets = join(dist, 'app', 'assets')
  for (const f of readdirSync(appAssets)) {
    if (f.endsWith('.js')) {
      const gz = gzipSync(readFileSync(join(appAssets, f))).length
      appGz = Math.max(appGz, gz)
    }
  }
} catch { /* no app bundle */ }

const limits = [
  ['main JS', mainGz, 400 * 1024],
  ['game JS', gameGz, 1024 * 1024],
  ['CSS', cssGz, 40 * 1024],
  ['app embed JS', appGz, 300 * 1024],
]
let failed = 0
for (const [name, size, limit] of limits) {
  const line = `${name}: ${(size / 1024).toFixed(1)}KB gzip (limit ${(limit / 1024).toFixed(0)}KB)`
  if (size > limit) { console.error('OVER ' + line); failed++ }
  else console.log('ok   ' + line)
}
process.exit(failed ? 1 : 0)
