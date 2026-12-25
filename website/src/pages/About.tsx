/**
 * About.tsx — author, license, attribution, and the honesty policy.
 */
import { Badge } from '../components/shadcn'

export default function About() {
  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold mb-1">About</h1>
        <p className="text-sm text-muted-foreground">
          Mamba in Depth — The SSM Deep-Dive Series · <Badge className="border-ambery text-ambery">Draft Edition</Badge>
        </p>
      </div>

      <section className="space-y-3">
        <h2 className="text-lg font-semibold">About the author</h2>
        <p className="leading-relaxed">
          <strong>Sean Wong</strong> is an Enterprise Architect, AI-Native Full-Stack
          Developer, and ACTA-certified Technical Trainer based in Singapore. He works at the
          intersection of agentic AI engineering and cybersecurity operations, designing
          secure, AI-augmented systems for high-stakes environments. Through training in
          Singapore and regulated industries, he helps engineers and technical leaders move
          from experimental AI pilots to resilient production systems.
        </p>
        <p className="leading-relaxed text-muted-foreground">
          This series grew out of that training work: the recurring question was not "which
          architecture wins" but "how do I reason about the trade-offs honestly, with math I
          can run myself." Every artifact here — books, tutorials, MambaLab, the game — is an
          attempt to make that reasoning hands-on.
        </p>
      </section>

      <section className="space-y-3">
        <h2 className="text-lg font-semibold">License & attribution</h2>
        <p className="leading-relaxed text-sm text-muted-foreground">
          All source code is <strong>MIT</strong>. Prose, curriculum, diagrams, and slides are{' '}
          <strong>CC BY-SA 4.0</strong>. The project is 100% FOSS: React, three.js,
          React Three Fiber, marked, Tailwind CSS, Vite, TypeScript — see{' '}
          <code>THIRD_PARTY_NOTICES.md</code> in the repository for the full attribution list,
          including the upstream research repositories this curriculum draws on
          (state-spaces/mamba, the SSD verification suite, the community Mamba-3
          implementations, InsideMamba, and the mamba-deep-dive notebooks).
        </p>
        <p className="leading-relaxed text-sm text-muted-foreground">
          Claims about Mamba-3 (trapezoidal discretization, rotary complex state, MIMO,
          benchmark deltas) are the <em>paper's</em> claims, cited as such: Lahoti, Li, Chen,
          Wang, Bick, Kolter, Dao, Gu — <em>Mamba-3: Improved Sequence Modeling using State
          Space Principles</em> (arXiv:2603.15569, ICLR 2026). Everything computed inside
          MambaLab and the toy models is illustrative modeling on synthetic data, at a
          deliberately tiny scale, and labeled as such wherever it appears.
        </p>
      </section>

      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Accessibility & privacy</h2>
        <p className="leading-relaxed text-sm text-muted-foreground">
          The portal aims for keyboard-first navigation (visible focus rings, skip link, ARIA
          roles on tabs and dialogs), respects prefers-reduced-images via system rendering,
          and stores <strong>nothing outside your browser</strong>: mastery tracking lives in
          localStorage, library uploads in IndexedDB. There is no backend, no analytics, no
          cookies. The embedded MambaLab frame is permission-scoped and resettable.
        </p>
      </section>
    </div>
  )
}
