#!/usr/bin/env node
/**
 * localstorage-roundtrip.mjs — exercises the REAL tracker-core logic (the same
 * module the browser uses) against an in-memory storage: load → mutate → export
 * → wipe → import → deep-equal, plus invalid-import rejection.
 * Pass condition: all assertions hold; exit 0.
 */
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const path = new URL('../../website/src/lib/tracker-core.js', import.meta.url).pathname
const src = readFileSync(path, 'utf8')
if (!src.includes("export const STORAGE_KEY")) {
  console.error('tracker-core.js not found at expected path')
  process.exit(1)
}
const core = await import(path)

const mem = (() => {
  const store = new Map()
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  }
})()

let failed = 0
const ok = (name, cond) => { if (!cond) { failed++; console.error('FAIL', name) } }

core.markVisit(mem, '/book')
core.markLab(mem, 'lab-l2-duality', true)
core.recordSelfCheck(mem, 'm1-q1', true)
core.recordGameScore(mem, 82)
core.recordGameScore(mem, 91)
const data = core.load(mem)
const s = core.summary(data)
ok('visit recorded', s.visitedCount === 1)
ok('lab recorded', s.labsDone === 1)
ok('self-check correct', s.checksCorrect === 1 && s.checksTotal === 1)
ok('game high score', s.highScore === 91 && s.rounds === 2)

const exported = core.exportJson(data)
const reimported = core.importJson(exported)
ok('roundtrip deep-equal', JSON.stringify(core.migrate(reimported)) === JSON.stringify(core.migrate(data)))

mem.removeItem(core.STORAGE_KEY)
ok('reset empties storage', core.load(mem).version === 1)

let threw = false
try { core.importJson('{"version": 7}') } catch { threw = true }
ok('invalid version rejected', threw)
let threw2 = false
try { core.importJson('not json at all') } catch { threw2 = true }
ok('invalid payload rejected', threw2)

console.log(`localStorage round-trip: ${8 - failed}/8 assertions hold`)
process.exit(failed ? 1 : 0)
