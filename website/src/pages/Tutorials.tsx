/**
 * Tutorials.tsx — index of the 8-part tutorial series, with status banners.
 */
import { Link } from 'react-router-dom'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, Badge } from '../components/shadcn'

const PARTS = [
  ['part-00-introduction', 'Part 0 — Orientation & Workspace Setup', 'Outcomes, audience, architecture diagram, roadmap, environment setup. Completed.', 'Status: Completed — workspace verified | Active: none | Next: Part 1 (numeric core)'],
  ['part-01-core-math', 'Part 1 — The Numeric Core', 'Discretization rules, kernels, scans, chunked SSD — the first tested code. Completed.', 'Status: Completed — tests green | Active: none | Next: Part 2 (duality lab UI)'],
  ['part-02-duality-lab', 'Part 2 — The Duality Lab', 'The scan/convolution equivalence made interactive, with browser timing. Completed.', 'Status: Completed — duality check < 1e-12 | Active: none | Next: Part 3 (selectivity)'],
  ['part-03-selectivity', 'Part 3 — The Selectivity Playground', 'Input-dependent Δ as a visible, ablatable policy. Completed.', 'Status: Completed — ablation slider works | Active: none | Next: Part 4 (SSD chunks)'],
  ['part-04-ssd-chunks', 'Part 4 — SSD Chunk Visualizer', 'Semiseparable masks and chunk-size invariance, drawn live. Completed.', 'Status: Completed — invariance asserted | Active: none | Next: Part 5 (Mamba-3)'],
  ['part-05-mamba3-mechanics', 'Part 5 — Mamba-3 Mechanics', 'Trapezoidal rule, the RoPE trick, MIMO arithmetic intensity. Completed.', 'Status: Completed — equivalence asserted | Active: none | Next: Part 6 (training)'],
  ['part-06-training-toy-models', 'Part 6 — Training the Toy Models', 'The NumPy trainer: gradient checks, two flavors, weight export. Completed.', 'Status: Completed — gradient checks pass | Active: none | Next: Part 7 (embed & deploy)'],
  ['part-07-embed-and-deploy', 'Part 7 — Embedding & Deploying', 'Sandboxed iframe embed, reset controls, GitHub Pages workflow, checks. Completed.', 'Status: Completed — workflow green | Active: none | Next: run the workbook labs'],
]

export default function Tutorials() {
  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">The MambaLab Tutorial Series</h1>
      <p className="text-muted-foreground mb-6 max-w-3xl">
        Eight parts that build the MambaLab reference application from a blank folder — each
        implementation step follows the same rhythm: <strong>The Target → The Concept → The
        Implementation → The Verification</strong>. The finished app is the one embedded at{' '}
        <Link className="text-signal" to="/live-demo">/live-demo</Link>, and its full source
        lives in <code>app/</code> of the repository.
      </p>
      <div className="grid gap-4 md:grid-cols-2">
        {PARTS.map(([slug, title, desc, status]) => (
          <Link key={slug} to={`/tutorials/${slug}`} className="focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-xl">
            <Card className="h-full hover:border-signal transition-colors">
              <CardHeader>
                <CardTitle className="text-base">{title}</CardTitle>
                <CardDescription>{desc}</CardDescription>
              </CardHeader>
              <CardContent>
                <Badge className="border-signal text-signal">{slug}</Badge>
                <p className="text-xs text-muted-foreground mt-2 font-mono">{status}</p>
              </CardContent>
            </Card>
          </Link>
        ))}
      </div>
    </div>
  )
}
