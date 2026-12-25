/**
 * Home.tsx — landing page: hero, module track, deliverable downloads, and the
 * "how to use this portal" triptych. Mirrors the sample site's track-first
 * navigation pattern (level tracks → missions) adapted to modules.
 */
import { Link } from 'react-router-dom'
import { Button, Card, CardContent, CardHeader, CardTitle, CardDescription, Badge } from '../components/shadcn'

const MODULES = [
  ['M1', 'The Quadratic Wall', 'Why attention gets expensive — and when that matters.'],
  ['M2', 'State Space Foundations', 'Continuous systems, discretization, the S4 lineage.'],
  ['M3', 'The Duality Principle', 'One model as recurrence AND convolution; parallel scans.'],
  ['M4', 'Mamba: Selectivity', 'Input-dependent Δ, B, C — a learned memory policy.'],
  ['M5', 'Mamba-2 & SSD', 'Scalar-A chunking; the attention bridge.'],
  ['M6', 'Mamba-3: Inference-First', 'Trapezoids, rotation, MIMO — the new Pareto frontier.'],
  ['M7', 'Training & Evaluation', 'Init recipes, normalization, honest benchmarking.'],
  ['M8', 'Hybrids & Deployment', 'Jamba/Granite/Nemotron ratios, serving, the agentic frontier.'],
]

const DOWNLOADS = [
  ['books/main-book.pdf', 'Main Book (PDF)', 'Draft Edition'],
  ['books/companion-workbook.pdf', 'Companion Workbook (PDF)', 'Labs + complete answer keys'],
  ['training/slide-deck.pptx', 'Slide Deck (PPTX)', 'Widescreen deck with speaker notes'],
  ['training/slide-deck.pdf', 'Slide Deck (PDF)', 'Same deck, print view'],
  ['training/student-guide.pdf', 'Student Guide (PDF)', 'Prep, summaries, action plan'],
  ['training/trainer-guide.pdf', 'Trainer Guide (PDF)', 'Run-of-show + facilitation cues'],
]

export default function Home() {
  return (
    <div className="space-y-10">
      <section className="rounded-2xl border bg-gradient-to-br from-[#101a2e] via-[#0b1220] to-[#0d1f2e] p-8 md:p-12">
        <div className="max-w-3xl">
          <Badge className="border-ambery text-ambery mb-4">Draft Edition · FOSS · MIT / CC BY-SA 4.0</Badge>
          <h1 className="text-3xl md:text-5xl font-bold leading-tight mb-4">
            Mamba in Depth
            <span className="block text-signal text-xl md:text-2xl mt-2 font-medium">
              State Space Models from First Principles to Production
            </span>
          </h1>
          <p className="text-muted-foreground text-base md:text-lg mb-6">
            A complete course on the Mamba family — selective state space models, State Space
            Duality, and Mamba-3's inference-first redesign — with two books, an 8-part
            tutorial series that builds a real application, trainer and student guides, a 3D
            state-space game, and the interactive MambaLab explorer embedded right here.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link to="/book">
              <Button size="lg">Read the Main Book</Button>
            </Link>
            <Link to="/live-demo">
              <Button size="lg" variant="secondary">
                Open MambaLab
              </Button>
            </Link>
            <Link to="/game">
              <Button size="lg" variant="outline">
                Play Stateflow Defender
              </Button>
            </Link>
          </div>
        </div>
      </section>

      <section>
        <h2 className="text-xl font-semibold mb-4">The module track</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {MODULES.map(([id, title, desc]) => (
            <Link key={id} to={`/book#${id.toLowerCase()}`} className="focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-xl">
              <Card className="h-full hover:border-signal transition-colors">
                <CardHeader>
                  <CardTitle className="text-sm text-signal">{id}</CardTitle>
                  <CardDescription className="text-foreground font-medium">{title}</CardDescription>
                </CardHeader>
                <CardContent className="text-sm text-muted-foreground">{desc}</CardContent>
              </Card>
            </Link>
          ))}
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>Learn it</CardTitle>
            <CardDescription>Books and tutorials, readable online</CardDescription>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground space-y-2">
            <p>
              The <Link className="text-signal" to="/book">Main Book</Link> and{' '}
              <Link className="text-signal" to="/workbook">Workbook</Link> render with search,
              rigor modes, and syntax highlighting. The{' '}
              <Link className="text-signal" to="/tutorials">tutorial series</Link> builds
              MambaLab step by step — every step compiles and is tested.
            </p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Touch it</CardTitle>
            <CardDescription>Interactive labs, 100% client-side</CardDescription>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground space-y-2">
            <p>
              <Link className="text-signal" to="/live-demo">MambaLab</Link> runs the numeric
              core in a sandboxed frame: discretization studio, duality checker, chunked-SSD
              mask, Mamba-3 mechanics, and a recall arena with two trained toy models.
            </p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Keep it</CardTitle>
            <CardDescription>Your progress, your machine</CardDescription>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground space-y-2">
            <p>
              A local mastery tracker records visited pages, completed labs, and self-check
              accuracy in <code>localStorage</code> — export, import, or reset anytime from{' '}
              <Link className="text-signal" to="/progress">Progress</Link>.
            </p>
          </CardContent>
        </Card>
      </section>

      <section>
        <h2 className="text-xl font-semibold mb-4">Downloads</h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {DOWNLOADS.map(([file, label, note]) => (
            <a
              key={file}
              href={`${import.meta.env.BASE_URL}downloads/${file}`}
              className="rounded-xl border p-4 hover:border-signal transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="font-medium text-sm">{label}</div>
              <div className="text-xs text-muted-foreground mt-1">{note}</div>
            </a>
          ))}
        </div>
        <p className="text-xs text-muted-foreground mt-3">
          Downloads ship inside the repository under <code>website/public/downloads/</code> so
          they are served by the same GitHub Pages site — no external file hosting.
        </p>
      </section>
    </div>
  )
}
