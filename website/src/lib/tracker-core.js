/**
 * tracker-core.js — the local mastery tracker (plain ESM, dependency-free so the
 * Node checks in tools/checks can exercise the exact same logic as the browser).
 *
 * Storage key: 'ssm-academy/progress/v1'. localStorage only — nothing leaves
 * the browser. Shape:
 * {
 *   version: 1,
 *   visited:   { [route]: ISO timestamp },
 *   labs:      { [labId]: { done: bool, ts } },
 *   selfcheck: { [questionId]: { correct: bool, ts } },
 *   game:      { highScore: number, rounds: number, lastPlayed: ISO | null },
 *   updatedAt: ISO | null
 * }
 */

export const STORAGE_KEY = 'ssm-academy/progress/v1'

/** @returns {Record<string, unknown>} */
export function emptyProgress() {
  return {
    version: 1,
    visited: {},
    labs: {},
    selfcheck: {},
    game: { highScore: 0, rounds: 0, lastPlayed: null },
    updatedAt: null,
  }
}

/**
 * Load progress from a localStorage-like store.
 * @param {{ getItem(k: string): string | null }} storage
 * @returns {Record<string, unknown>}
 */
export function load(storage) {
  try {
    const raw = storage.getItem(STORAGE_KEY)
    if (!raw) return emptyProgress()
    const data = JSON.parse(raw)
    return migrate(data)
  } catch {
    return emptyProgress()
  }
}

/**
 * Persist progress.
 * @param {{ getItem(k: string): string | null, setItem(k: string, v: string): void }} storage
 * @param {Record<string, unknown>} data
 */
export function save(storage, data) {
  const next = { ...data, updatedAt: new Date().toISOString() }
  storage.setItem(STORAGE_KEY, JSON.stringify(next))
  return next
}

/** Forward-migrate older shapes. @param {Record<string, unknown>} data */
export function migrate(data) {
  const base = emptyProgress()
  return {
    ...base,
    ...data,
    visited: typeof data.visited === 'object' && data.visited ? data.visited : {},
    labs: typeof data.labs === 'object' && data.labs ? data.labs : {},
    selfcheck: typeof data.selfcheck === 'object' && data.selfcheck ? data.selfcheck : {},
    game:
      typeof data.game === 'object' && data.game
        ? { ...base.game, ...data.game }
        : base.game,
  }
}

/** @param storage @param {string} route */
export function markVisit(storage, route) {
  const data = load(storage)
  data.visited[route] = new Date().toISOString()
  return save(storage, data)
}

/** @param storage @param {string} labId @param {boolean} done */
export function markLab(storage, labId, done = true) {
  const data = load(storage)
  data.labs[labId] = { done, ts: new Date().toISOString() }
  return save(storage, data)
}

/** @param storage @param {string} questionId @param {boolean} correct */
export function recordSelfCheck(storage, questionId, correct) {
  const data = load(storage)
  data.selfcheck[questionId] = { correct, ts: new Date().toISOString() }
  return save(storage, data)
}

/** @param storage @param {number} score */
export function recordGameScore(storage, score) {
  const data = load(storage)
  data.game.rounds = (data.game.rounds || 0) + 1
  data.game.lastPlayed = new Date().toISOString()
  if (score > (data.game.highScore || 0)) data.game.highScore = score
  return save(storage, data)
}

/**
 * Serialize for export (download / copy).
 * @param {Record<string, unknown>} data
 * @returns {string}
 */
export function exportJson(data) {
  return JSON.stringify({ ...data, exportedAt: new Date().toISOString() }, null, 2)
}

/**
 * Import a previously exported payload. Throws on invalid shape.
 * @param {string} json
 * @returns {Record<string, unknown>}
 */
export function importJson(json) {
  const parsed = JSON.parse(json)
  if (!parsed || typeof parsed !== 'object') throw new Error('invalid payload: not an object')
  if (parsed.version !== 1) throw new Error(`unsupported payload version: ${parsed.version}`)
  const { exportedAt: _, ...payload } = parsed // export metadata, not progress
  const migrated = migrate(payload)
  // timestamps must parse
  for (const bucket of [migrated.visited, migrated.labs, migrated.selfcheck]) {
    for (const v of Object.values(bucket)) {
      const ts = typeof v === 'string' ? v : v && v.ts
      if (ts && Number.isNaN(new Date(ts).getTime())) throw new Error('invalid timestamp in payload')
    }
  }
  return migrated
}

/** @param {{ removeItem(k: string): void }} storage */
export function reset(storage) {
  storage.removeItem(STORAGE_KEY)
  return emptyProgress()
}

/**
 * Summary counts for the dashboard widget.
 * @param {Record<string, unknown>} data
 */
export function summary(data) {
  const labs = data.labs || {}
  const checks = data.selfcheck || {}
  const checksTotal = Object.keys(checks).length
  const checksCorrect = Object.values(checks).filter((c) => c && c.correct).length
  return {
    visitedCount: Object.keys(data.visited || {}).length,
    labsDone: Object.values(labs).filter((l) => l && l.done).length,
    labsTotal: Object.keys(labs).length,
    checksTotal,
    checksCorrect,
    accuracy: checksTotal ? checksCorrect / checksTotal : null,
    highScore: (data.game && data.game.highScore) || 0,
    rounds: (data.game && data.game.rounds) || 0,
  }
}
