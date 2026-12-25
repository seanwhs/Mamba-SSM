# Third-Party Notices

This project is built exclusively on Free and Open-Source Software (FOSS). This file
attributes the third-party packages and projects it relies on or drew from. All license
references below were verified against the dependency lockfiles in this repository.

## 1. Runtime and build dependencies (website)

Direct dependencies declared in `website/package.json` (licenses per
`website/package-lock.json`):

| Package | License | Use |
|---|---|---|
| react, react-dom | MIT | UI runtime |
| react-router-dom (react-router) | MIT | Client-side routing |
| three | MIT | WebGL engine for the Stateflow Defender game |
| @react-three/fiber | MIT | React renderer for three.js |
| @react-three/drei | MIT | three.js helpers (controls, environment) |
| marked | MIT | Markdown rendering for online readers |

Build/dev: vite (MIT), @vitejs/plugin-react (MIT), typescript (Apache-2.0), tailwindcss
(MIT), postcss (MIT), autoprefixer (MIT), @types/react / @types/react-dom (MIT).

## 2. Runtime and build dependencies (app — MambaLab)

Direct dependencies declared in `app/package.json`: react, react-dom (MIT).
Build/dev: vite, @vitejs/plugin-react, typescript, @types/* as above.

## 3. Development-time data generation

- Python 3.12 + NumPy (BSD-3-Clause) power `app/tools/train_recall.py`, the offline
  script that trains the toy associative-recall weights shipped as JSON in
  `app/public/weights/`. NumPy is a development-time utility only; the shipped
  application and website have no Python dependency at runtime.

## 4. Fonts and icons

The website uses the local system font stack (system-ui / UI-supplied fonts) and inline
SVG icons; no third-party font or icon files are bundled or fetched at runtime.

## 5. Projects that informed this curriculum (ideas, not copied code)

Unless a file says otherwise, all code in this repository was written from scratch for this
project. The following FOSS projects and papers shaped the architecture descriptions and
exercises; each is attributed to its authors under its own license:

- `state-spaces/mamba` and `state-spaces/s4` (Apache-2.0) — Gu & Dao. Canonical selective
  SSM and S4 implementations; reference for architecture conventions (d_state, d_conv,
  expand, dt init ranges).
- `state-spaces/state-space-duality` (Apache-2.0) — Dao & Gu. The Mamba-2 SSD paper's
  official repository.
- `mamba3-jax` (Apache-2.0, © 2026 Cosmo Santoni) — independent community Mamba-3
  reimplementation; used as architecture ground truth (chunked SSD, trapezoidal gate,
  rotary B/C, MIMO cache layout).
- `mamba3-ssm` (MIT, © 2026 Aiyoniganmaaiya) — community Mamba-3 training stack; used for
  hyperparameter defaults and training-preset framing.
- `InsideMamba` — first-principles walkthrough of the Mamba lineage (S6 scan, chunked SSD,
  Mamba-3 SISO/MIMO); used for pedagogy sequencing.
- `mamba-deep-dive` — S4/SSM/Mamba teaching notebooks by Nepal & Schürlein; used for the
  S4 foundations module.
- The uploaded editorial article "AI's Next New Thing Could Be an Old Idea: Why Recurrent
  Neural Networks Are Making a Comeback in 2027" — the curriculum's editorial backbone
  (quadratic-wall economics, hybrid families, deployment caveats, frontier sections).
- The mirrored "Better Computing" training site (structural/aesthetic reference only; no
  assets or text from the mirror are redistributed here).

## 6. Papers referenced in the curriculum

- Vaswani et al., "Attention Is All You Need" (arXiv:1706.03762).
- Gu, Goel, Ré, "Efficiently Modeling Long Sequences with Structured State Spaces (S4)"
  (arXiv:2111.00396). Gu, Gupta, Goel, Ré (S4D lineage papers, arXiv:2206.11893).
- Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
  (arXiv:2312.00752).
- Dao & Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through
  Structured State Space Duality" (arXiv:2405.21060).
- Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu, "Mamba-3: Improved Sequence Modeling
  using State Space Principles" (arXiv:2603.15569, ICLR 2026).
- Lieber et al., "Jamba: A Hybrid Transformer-Mamba Language Model" (arXiv:2403.19844).

Licenses of referenced upstream projects: see section 5. All claims attributed to these
papers are reported as the papers' claims, not as independent measurements.
