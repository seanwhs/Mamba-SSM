/**
 * Library.tsx — Dynamic Content Uploader & Library. Uploads persist in
 * IndexedDB; the whole library exports/imports as a JSON manifest (text inline,
 * binaries as data URLs). Works fully offline.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle } from '../components/shadcn'
import {
  openLibrary,
  makeItem,
  exportManifest,
  importManifest,
} from '../lib/library-db'

type LibraryAdapter = Awaited<ReturnType<typeof openLibrary>>

type Item = {
  id: string
  name: string
  kind: string
  mime: string
  size: number
  addedAt: string
  data: Blob | string
}

const KINDS = ['book', 'doc', 'comic', 'video', 'slide', 'guide', 'story', 'other'] as const

export default function Library() {
  const [adapter, setAdapter] = useState<LibraryAdapter | null>(null)
  const [items, setItems] = useState<Item[]>([])
  const [notice, setNotice] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)
  const manifestRef = useRef<HTMLInputElement | null>(null)
  const [kind, setKind] = useState<(typeof KINDS)[number]>('doc')

  const refresh = useCallback(async (a: LibraryAdapter) => {
    const all = (await a.getAll()) as Item[]
    setItems(all.sort((a2, b2) => b2.addedAt.localeCompare(a2.addedAt)))
  }, [])

  useEffect(() => {
    openLibrary().then((a) => {
      setAdapter(a)
      refresh(a)
    })
  }, [refresh])

  async function handleFiles(files: FileList | null) {
    if (!adapter || !files?.length) return
    let count = 0
    for (const file of Array.from(files)) {
      try {
        const item = makeItem({ name: file.name, type: file.type, size: file.size, data: file }, kind)
        await adapter.put(item)
        count++
      } catch (e) {
        setNotice(`Could not store ${file.name}: ${String(e)}`)
      }
    }
    if (count) setNotice(`Added ${count} item${count > 1 ? 's' : ''} to the local library.`)
    refresh(adapter)
  }

  async function download(item: Item) {
    const url =
      item.data instanceof Blob ? URL.createObjectURL(item.data) : URL.createObjectURL(new Blob([item.data], { type: item.mime }))
    const a = document.createElement('a')
    a.href = url
    a.download = item.name
    a.click()
    URL.revokeObjectURL(url)
  }

  async function exportJsonManifest() {
    if (!adapter) return
    const io = {
      blobToDataUrl: (blob: Blob) =>
        new Promise<string>((resolve, reject) => {
          const fr = new FileReader()
          fr.onload = () => resolve(String(fr.result))
          fr.onerror = () => reject(fr.error)
          fr.readAsDataURL(blob)
        }),
      dataUrlToBlob: (url: string) => fetch(url).then((r) => r.blob()),
    }
    const manifest = await exportManifest(adapter, io)
    const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `ssm-academy-library-manifest-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  async function importJsonManifest(file: File) {
    if (!adapter) return
    try {
      const text = await file.text()
      const io = {
        blobToDataUrl: async () => '',
        dataUrlToBlob: (url: string) => fetch(url).then((r) => r.blob()),
      }
      const n = await importManifest(adapter, io, JSON.parse(text))
      setNotice(`Imported ${n} library items from the manifest.`)
      refresh(adapter)
    } catch (e) {
      setNotice(`Manifest import failed: ${String(e)}`)
    }
  }

  const totalBytes = items.reduce((s, i) => s + (i.size || 0), 0)

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold">Content Library</h1>
        <p className="text-sm text-muted-foreground mt-1">
          Your local collection of course artifacts — books, docs, comics, videos, slides,
          guides, stories. Stored in IndexedDB on this device; nothing uploads anywhere.
        </p>
        {adapter && (
          <Badge className="mt-2 border-signal text-signal">
            storage: {adapter.kind === 'indexeddb' ? 'IndexedDB' : 'in-memory (this page view only)'}
          </Badge>
        )}
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Add content</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center gap-3">
          <label className="text-sm" htmlFor="lib-kind">
            Kind
            <select
              id="lib-kind"
              value={kind}
              onChange={(e) => setKind(e.target.value as (typeof KINDS)[number])}
              className="ml-2 rounded-md border border-input bg-background px-2 py-1 text-sm"
            >
              {KINDS.map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>
          <input
            ref={fileRef}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
            aria-hidden="true"
            tabIndex={-1}
          />
          <Button onClick={() => fileRef.current?.click()}>Upload files…</Button>
          <input
            ref={manifestRef}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) importJsonManifest(f)
            }}
            aria-hidden="true"
            tabIndex={-1}
          />
          <Button variant="outline" onClick={() => manifestRef.current?.click()}>
            Import manifest…
          </Button>
          <Button variant="outline" onClick={exportJsonManifest} disabled={!items.length}>
            Export manifest (JSON)
          </Button>
          {notice && <p className="text-sm text-signal w-full">{notice}</p>}
        </CardContent>
      </Card>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {items.map((item) => (
          <Card key={item.id}>
            <CardHeader>
              <CardTitle className="text-sm flex items-center justify-between gap-2">
                <span className="truncate">{item.name}</span>
                <Badge className="border-signal text-signal">{item.kind}</Badge>
              </CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground space-y-2">
              <div>
                {item.mime} · {(item.size / 1024).toFixed(1)} KB ·{' '}
                {new Date(item.addedAt).toLocaleString()}
              </div>
              {typeof item.data === 'string' && item.data.length < 2000 && (
                <div className="max-h-20 overflow-hidden rounded border p-2 font-mono">
                  {item.data.slice(0, 200)}…
                </div>
              )}
              <div className="flex gap-2">
                <Button size="sm" variant="outline" onClick={() => download(item)}>
                  Download
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={async () => {
                    if (adapter) {
                      await adapter.remove(item.id)
                      refresh(adapter)
                    }
                  }}
                >
                  Remove
                </Button>
              </div>
            </CardContent>
          </Card>
        ))}
        {items.length === 0 && (
          <Card className="sm:col-span-2 lg:col-span-3">
            <CardContent className="p-8 text-center text-sm text-muted-foreground">
              The library is empty. Upload a file, or export some worksheets from the
              Worksheets page and bring them back here later.
            </CardContent>
          </Card>
        )}
      </div>
      {items.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {items.length} item(s) · {(totalBytes / 1024).toFixed(1)} KB total · manifests round-trip
          binaries as data URLs so backups stay a single JSON file.
        </p>
      )}
    </div>
  )
}
