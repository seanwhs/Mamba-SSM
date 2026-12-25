/**
 * LiveDemo.tsx — the embedded MambaLab application, served from the prebuilt
 * static bundle in /app/ (copied into the site at build time) inside a
 * sandboxed iframe. Controls: reset sandbox state, view source, open the
 * matching tutorial step, and full-screen. The banner states client-side
 * sandbox mode explicitly.
 */
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Button, Badge } from '../components/shadcn'

const APP_PATH = `${import.meta.env.BASE_URL}app/index.html`

export default function LiveDemo() {
  const frameRef = useRef<HTMLIFrameElement | null>(null)
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null)
  const [fullscreen, setFullscreen] = useState(false)

  // listen for fullscreen changes so the button label stays honest
  useEffect(() => {
    const onChange = () => setFullscreen(Boolean(document.fullscreenElement))
    document.addEventListener('fullscreenchange', onChange)
    return () => document.removeEventListener('fullscreenchange', onChange)
  }, [])

  function resetSandbox() {
    const frame = frameRef.current
    if (frame?.contentWindow) {
      // same-origin (bundle is served from this site) — clear app-local keys,
      // then tell the app itself to reset any in-memory state
      try {
        const win = frame.contentWindow
        win.localStorage.removeItem('mamabalab/state/v1')
        win.localStorage.removeItem('mamabalab/arena/v1')
        win.postMessage({ type: 'ssm-academy:reset' }, '*')
      } catch {
        // storage blocked — the in-app reset listener still runs
        frame.contentWindow.postMessage({ type: 'ssm-academy:reset' }, '*')
      }
      frame.src = APP_PATH // full reload for a guaranteed clean slate
    }
  }

  function toggleFullscreen() {
    if (!wrap) return
    if (document.fullscreenElement) {
      document.exitFullscreen()
    } else {
      wrap.requestFullscreen().catch(() => {
        /* denied — the button simply does nothing visible */
      })
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3 justify-between">
        <div>
          <h1 className="text-2xl font-bold">MambaLab — live reference application</h1>
          <p className="text-sm text-muted-foreground mt-1">
            The tutorial series' finished product, running entirely in your browser.
          </p>
        </div>
        <Badge className="border-ambery text-ambery">Running in client-side sandbox mode</Badge>
      </div>

      <p className="text-sm text-muted-foreground max-w-3xl">
        This is the <code>app/</code> package built as a static bundle (relative asset paths,{' '}
        <code>base: &quot;./&quot;</code>) and served from{' '}
        <code>website/public/app/</code> — the same trick that keeps it working on GitHub Pages
        subpaths. No backend, no telemetry: the numeric core runs on your device. For the
        full-stack story (GPU kernels, real training runs), see the local setup instructions in{' '}
        <code>app/README.md</code> — the embedded build intentionally ships the client-side
        adapter only.
      </p>

      <div className="flex flex-wrap gap-2 no-print">
        <Button variant="outline" size="sm" onClick={resetSandbox}>
          ⟲ Reset / sandbox state
        </Button>
        <a href={`${import.meta.env.BASE_URL}app/index.html`} target="_blank" rel="noreferrer">
          <Button variant="outline" size="sm">
            Open standalone ↗
          </Button>
        </a>
        <a
          href="https://github.com/YOUR-ORG/mamba-ssm-academy/tree/main/app"
          target="_blank"
          rel="noreferrer"
        >
          <Button variant="outline" size="sm">
            View source ↗
          </Button>
        </a>
        <Link to="/tutorials/part-01-core-math">
          <Button variant="outline" size="sm">
            Open tutorial step →
          </Button>
        </Link>
        <Button variant="outline" size="sm" onClick={toggleFullscreen}>
          {fullscreen ? '⤢ Exit full screen' : '⤡ Full screen'}
        </Button>
      </div>

      <div ref={setWrap} className="rounded-xl border overflow-hidden bg-[#0b1220]">
        <iframe
          ref={frameRef}
          src={APP_PATH}
          title="MambaLab — interactive state space model explorer"
          className="w-full h-[720px]"
          sandbox="allow-scripts allow-same-origin allow-pointer-lock"
        />
      </div>

      <p className="text-xs text-muted-foreground">
        The frame is permission-scoped (no forms, no popups). Local setup for the complete
        developer workflow: <code>cd app &amp;&amp; npm ci &amp;&amp; npm test &amp;&amp; npm run dev</code>.
      </p>
    </div>
  )
}
