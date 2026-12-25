/**
 * library-db.js — Dynamic Content Library persistence (plain ESM, Node-safe).
 *
 * Uploads (books, docs, comics, videos, slides, guides, stories) are stored as
 * blobs in IndexedDB (database 'ssm-academy-library', store 'items'), with a
 * JSON manifest export/import for backup and sharing. When IndexedDB is not
 * available (tests, private modes), a memory adapter with the same interface is
 * used so the app keeps working.
 */

export const DB_NAME = 'ssm-academy-library'
export const STORE = 'items'
export const DB_VERSION = 1

/**
 * Memory adapter — same async interface as the IndexedDB adapter.
 * @returns {{ getAll(): Promise<unknown[]>, put(item: unknown): Promise<void>,
 *   remove(id: string): Promise<void>, clear(): Promise<void> }}
 */
export function createMemoryAdapter() {
  /** @type {Map<string, unknown>} */
  const map = new Map()
  return {
    async getAll() {
      return Array.from(map.values())
    },
    async put(item) {
      map.set(item.id, item)
    },
    async remove(id) {
      map.delete(id)
    },
    async clear() {
      map.clear()
    },
  }
}

/**
 * IndexedDB adapter. Resolves to a memory adapter if indexedDB is unavailable.
 * @returns {Promise<{ getAll(): Promise<unknown[]>, put(item: unknown): Promise<void>,
 *   remove(id: string): Promise<void>, clear(): Promise<void>, kind: string }>}
 */
export async function openLibrary() {
  if (typeof indexedDB === 'undefined') {
    const mem = createMemoryAdapter()
    return { ...mem, kind: 'memory' }
  }
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION)
    req.onupgradeneeded = () => {
      const d = req.result
      if (!d.objectStoreNames.contains(STORE)) {
        d.createObjectStore(STORE, { keyPath: 'id' })
      }
    }
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })
  const wrap = (request) =>
    new Promise((resolve, reject) => {
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    })
  return {
    kind: 'indexeddb',
    async getAll() {
      return wrap(db.transaction(STORE, 'readonly').objectStore(STORE).getAll())
    },
    async put(item) {
      return wrap(db.transaction(STORE, 'readwrite').objectStore(STORE).put(item))
    },
    async remove(id) {
      return wrap(db.transaction(STORE, 'readwrite').objectStore(STORE).delete(id))
    },
    async clear() {
      return wrap(db.transaction(STORE, 'readwrite').objectStore(STORE).clear())
    },
  }
}

/**
 * Normalize + validate an uploaded item before storing.
 * @param {{ name: string, type: string, size: number, data: Blob | string }} file
 * @param {string} kind one of: book, doc, comic, video, slide, guide, story, other
 * @returns {{ id: string, name: string, kind: string, mime: string, size: number,
 *   addedAt: string, data: Blob | string }}
 */
export function makeItem(file, kind = 'other') {
  const KINDS = ['book', 'doc', 'comic', 'video', 'slide', 'guide', 'story', 'other']
  if (!KINDS.includes(kind)) throw new Error(`unknown library kind: ${kind}`)
  if (!file.name) throw new Error('item needs a name')
  if (!file.data) throw new Error('item needs data')
  return {
    id: `lib-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
    name: file.name,
    kind,
    mime: file.type || 'application/octet-stream',
    size: file.size ?? (typeof file.data === 'string' ? file.data.length : 0),
    addedAt: new Date().toISOString(),
    data: file.data,
  }
}

/**
 * Export a manifest: metadata + text items inline, binary items as data URLs.
 * @param {{ getAll(): Promise<unknown[]> }} adapter
 * @param {{ blobToDataUrl(blob: Blob): Promise<string> }} io
 * @returns {Promise<{ manifestVersion: number, exportedAt: string, items: unknown[] }>}
 */
export async function exportManifest(adapter, io) {
  const items = []
  for (const item of await adapter.getAll()) {
    const meta = { ...item }
    if (item.data instanceof Blob) {
      meta.data = await io.blobToDataUrl(item.data)
      meta.encoding = 'data-url'
    } else {
      meta.encoding = 'text'
    }
    items.push(meta)
  }
  return { manifestVersion: 1, exportedAt: new Date().toISOString(), items }
}

/**
 * Import a manifest previously produced by exportManifest.
 * @param {{ put(item: unknown): Promise<void> }} adapter
 * @param {{ dataUrlToBlob(url: string): Promise<Blob> }} io
 * @param {unknown} manifest
 */
export async function importManifest(adapter, io, manifest) {
  if (!manifest || manifest.manifestVersion !== 1 || !Array.isArray(manifest.items)) {
    throw new Error('invalid manifest: expected { manifestVersion: 1, items: [...] }')
  }
  for (const raw of manifest.items) {
    const item = { ...raw }
    if (item.encoding === 'data-url') {
      item.data = await io.dataUrlToBlob(item.data)
    }
    delete item.encoding
    await adapter.put(item)
  }
  return (await adapter.getAll()).length
}
