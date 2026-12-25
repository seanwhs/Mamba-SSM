# Series Bible — Mamba in Depth (canonical reference for all contributors and generators)

This file is the single source of truth for naming, structure, terminology, and claims across
the books, tutorial series, slide deck, guides, MambaLab application, and website.
If any document disagrees with this file, this file wins.

## 1. Identity

| Field | Value |
|---|---|
| Series title | **The SSM Deep-Dive Series** |
| Main book title | **Mamba in Depth: State Space Models from First Principles to Production** |
| Workbook title | **The Mamba Workbook: Labs, Exercises, and Answer Keys** |
| Slide deck | **Mamba in Depth — Course Deck** |
| Trainer guide | **Mamba in Depth — Trainer Guide** |
| Student guide | **Mamba in Depth — Student Guide** |
| Repository name (VITE_BASE) | `mamba-ssm-academy` |
| Edition label (books + deck covers, headers, footers) | **Draft Edition** |
| Author | Sean Wong (bio in §9) |
| License | Code: MIT. Prose, diagrams, slides: CC BY-SA 4.0. Third-party notices: `THIRD_PARTY_NOTICES.md` |
| Language | English (en) |

## 2. Configuration decisions (Section 0 of the master prompt, resolved)

- **Topic:** the Mamba family of selective state-space models — Mamba-1 (S6), Mamba-2 (SSD /
  State Space Duality), Mamba-3 (exponential-trapezoidal discretization, rotary complex state,
  MIMO), plus hybrids and deployment.
- **Chapters:** 8 modules, M1–M8 (M0 = orientation, tutorial Part 0 only).
- **Tech stack (tutorial series + application):** TypeScript 5.x, React 19, Vite 7, Node.js 22 LTS
  for tooling. Python 3.12 + NumPy appear **only** in the offline weight-training script
  (`app/tools/train_recall.py`), clearly labeled as a development-time utility, not a runtime
  dependency.
- **Audience:** working adults returning to study — software engineers, ML engineers, data
  scientists, and technical leads; examples use Singapore/regulated-industry flavor
  (illustrative modeling only, no claims about real agencies).
- **Duration / delivery:** 6-week self-paced cohort (≈5 h/week) **and** a 2-day workshop
  (2 × 7 contact hours). The trainer guide maps both.
- **Source materials (faithful starting points, expanded):** the uploaded article
  "AI's Next New Thing Could Be an Old Idea…" (narrative backbone), the community Mamba-3
  implementations (architecture ground truth), the SSD verification suite
  (`state_space_duality`), the InsideMamba lineage, the mamba-deep-dive notebooks, and the
  mirrored "Better Computing" sample site (structure/aesthetics reference only).

## 3. Module map (canonical numbering)

| Module | Title | Core question | Primary source anchors |
|---|---|---|---|
| M0 | Orientation & Setup | What will I build and why? | Part 00 tutorial; README |
| M1 | The Quadratic Wall | Why does attention get expensive, and when does it matter? | Article §1, §4; Attention Is All You Need |
| M2 | State Space Foundations | What is an SSM and how does continuous math become code? | Article §2; S4/S4D papers; mamba-deep-dive `ssm.ipynb` |
| M3 | The Duality Principle | How can one model be both a recurrence and a convolution? | Article §3; `state_space_duality` experiments 1–3 |
| M4 | Mamba: Selectivity | What does input-dependence buy, and what does it cost? | Article §2; InsideMamba Mamba-1 chapter; Mamba paper |
| M5 | Mamba-2 & SSD | How does scalar-A plus chunking make training tensor-core friendly? | Article §2; InsideMamba Mamba-2 chapter; SSD paper |
| M6 | Mamba-3: Inference-First | How do trapezoids, rotation, and MIMO move the quality–latency frontier? | Article §2–3; the three Mamba-3 repos |
| M7 | Training & Evaluation | How are these models trained, initialized, and honestly benchmarked? | Article §11–12; repo training docs |
| M8 | Hybrids, Deployment & the Frontier | Where do these models ship, and what comes next? | Article §5–10, §12–13 |

Four-Question Framework (What / Why / When / How) is applied to every major concept; every
module has ≥1 Pitfall Trap Lab (named trap, reproducible scenario, corrective derivation,
self-check with revealed answer).

## 4. Prerequisite badges (machine-readable)

Format: `prereqs: [m0, py-basic, js-basic]` in module front matter. Chips are warnings, not gates.
Canonical badge ids: `m0`–`m8`, `py-basic`, `js-basic`, `ts-basic`, `linear-algebra`, `node-basic`.

## 5. Rigor toggles (author once, filter at render)

Three persisted modes: **Applied / Simulation** (default), **Analytical / Standard**,
**Deep-Dive / Formal**. Content blocks in Markdown use fenced conventions the generators and the
website both understand:

```
:::rigor{level=deep}          → shown only in Deep-Dive (boxed in print, hidden online below Deep)
:::rigor{level=standard}      → shown in Standard and Deep-Dive
:::rigor{level=applied}       → shown in all modes (default when unmarked)
:::lab{id="m3-trap-1" title="The Truncated Kernel Trap"}
:::keyconcept{title="..."}
:::fourq what="..." why="..." when="..." how="..."
```

Print rules: books include all levels, boxed and labeled by level. Website: toggle filters.
Default mode online: Applied.

## 6. MambaLab — the reference application (repo `app/`, embedded at website `/live-demo`)

- **Name:** MambaLab. Tagline: "Touch the math behind Mamba."
- **Stack:** React 19 + Vite 7 + TypeScript; numeric core is dependency-free ES modules with
  JSDoc types (`app/src/core/*.js`) importable both by Vite and by `node` (used by checks/tests).
- **Tabs:** Discretization Studio · Duality Lab · Selectivity Playground · SSD Chunk Visualizer ·
  Mamba-3 Mechanics · Recall Arena.
- **Pre-trained toy weights:** `app/public/weights/*.json`, produced by
  `app/tools/train_recall.py` (NumPy, dev-time only). Both a Mamba-2-flavor (exponential-Euler,
  SISO) and a Mamba-3-flavor (trapezoidal + rotary B/C, SISO) model are trained on the same
  synthetic associative-recall task; the app and the workbook compare them.
- **All numerics are illustrative modeling on synthetic data.** No claims about real agencies or
  deployments.
- Build: `base: "./"`, output copied to `website/public/app/` (embedded via sandboxed iframe).
- Embedded-route controls: Reset / Sandbox State, View Source, Open Tutorial Step, full-screen
  toggle, "Running in client-side sandbox mode" banner.

## 7. Website (`website/`) — portal routes

`/` home · `/book` · `/workbook` · `/tutorials` + `/tutorials/:slug` · `/student-guide` ·
`/live-demo` · `/game` (**Stateflow Defender** 3D game) · `/library` (IndexedDB content library,
JSON manifest export/import) · `/progress` (localStorage mastery tracker) · `/worksheets`
(print-styled worksheets + JSON/CSV problem bank export) · `/about`.
Search spans books + tutorials + guides. Stack: React 19, Vite 7, TypeScript, Tailwind CSS 3,
shadcn-style owned components (no closed-source UI), React Router DOM v7, React Three Fiber +
drei. Mastery tracker keys: `ssm-academy/progress/v1`. Library DB: `ssm-academy-library`.

## 8. Canonical terminology (use exactly)

selective state space model (SSM) · state space duality (SSD) · semi-separable matrix ·
zero-order hold (ZOH) · exponential-Euler · exponential-trapezoidal rule · trapezoidal gate
(λ) · discretization step (Δ) · decay (α) · selectivity · parallel scan · associative recall ·
KV cache · arithmetic intensity · MIMO/SISO · rank-R write · BCNorm · rotary complex state ·
hybrid ratio (e.g., 6:1) · hardware lottery · Pitfall Trap Lab · Four-Question Framework ·
rigor modes (Applied, Standard, Deep-Dive).

**Number conventions:** α, β, γ, Δ, λ are fine in print and web. In code always ASCII
(`alpha`, `beta`, `gamma`, `delta`, `lam`). Never invent equations not present in the sources.

## 9. Author bio (fixed text, use verbatim, adapt intro per venue)

> Sean Wong is an Enterprise Architect, AI-Native Full-Stack Developer, and ACTA-certified
> Technical Trainer based in Singapore. He works at the intersection of agentic AI engineering
> and cybersecurity operations, designing secure, AI-augmented systems for high-stakes
> environments. Through training in Singapore and regulated industries, he helps engineers and
> technical leaders move from experimental AI pilots to resilient production systems.

## 10. Citation & honesty policy

- Facts about Mamba-3 cite the paper *Mamba-3: Improved Sequence Modeling using State Space
  Principles* (Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu; arXiv:2603.15569, ICLR 2026) and/or
  the three community repos (mamba3-jax — Apache-2.0; mamba3-ssm — MIT; mamba3-pytorch — no
  license: cite ideas, do not reproduce its code).
- Paper claims (e.g., "+2.2 vs Transformers at 1.5B", "d_state 64 ≈ Mamba-2 128") are always
  attributed as **paper-reported results**, never as our measurements.
- Everything synthetic (toy tasks, training runs, benchmarks in MambaLab) is labeled
  **illustrative modeling / sample data**.
- The 2027 RNN-comeback narrative and hybrid families (Jamba, IBM Granite 4.0, NVIDIA
  Nemotron-H, Gated DeltaNet) follow the uploaded article, which is the curriculum's editorial
  source; frame forward-looking statements as the article's argument, not as settled fact.

## 11. Editorial style

Dummies-friendly; define jargon at first use; 3–5 sentence paragraphs; every section ≥150 words
of body; no "new in this edition" claims; no prompt meta-commentary; both books carry the
Draft Edition label on cover, headers, and footers while remaining complete. No placeholders
anywhere. No LaTeX in Word-facing content — math is Unicode-lite prose plus code blocks.
