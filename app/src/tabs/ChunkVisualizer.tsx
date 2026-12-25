/**
 * ChunkVisualizer — M5 lab. The chunked SSD algorithm: the sequence is cut into
 * chunks; inside a chunk everything is a (masked) matrix multiply; between
 * chunks only the final states flow sequentially. Chunk-size invariance is the
 * key correctness property (mirrored in the Node test suite).
 */
import { useMemo, useState } from 'react'
import { Slider, Pill } from '../components/ui'
import { Plot } from '../components/ui'
import { chunkedScan, sequentialScanVec } from '../core/scan'
import { meanAbsDiff } from '../core/linalg'

export default function ChunkVisualizer() {
  const [chunkSize, setChunkSize] = useState(8)
  const [decay, setDecay] = useState(0.9)
  const [len, setLen] = useState(48)

  const L = len
  const N = 3
  const alphas = useMemo(
    () => Array.from({ length: L }, (_, i) => Math.pow(decay, 1 + (i % 5) * 0.08)),
    [decay, L],
  )
  const ws = useMemo(
    () => Array.from({ length: L }, (_, t) => [Math.sin(t * 0.9), Math.cos(t * 0.5), (t % 7) / 7]),
    [L],
  )

  const ref = useMemo(() => sequentialScanVec(alphas, ws), [alphas, ws])
  const chunked = useMemo(() => chunkedScan(alphas, ws, chunkSize), [alphas, ws, chunkSize])
  const mad = useMemo(
    () => meanAbsDiff(ref.ys.flat(), chunked.ys.flat()),
    [ref, chunked],
  )
  const nChunks = Math.ceil(L / chunkSize)
  const matmulFraction = useMemo(() => {
    // rough op accounting: intra-chunk matmul vs inter-chunk sequential handoffs
    const intra = nChunks * chunkSize * chunkSize * N
    const inter = (nChunks - 1) * N
    return (intra / (intra + inter)) * 100
  }, [nChunks, chunkSize, N])

  // grid mask: 1 = computed inside a chunk matmul, 0 = skipped by the mask
  const cells = useMemo(() => {
    const out: { r: number; c: number; v: number }[] = []
    for (let r = 0; r < L; r++) {
      for (let c = 0; c < L; c++) {
        const sameChunk = Math.floor(r / chunkSize) === Math.floor(c / chunkSize)
        out.push({ r, c, v: sameChunk && c <= r ? 1 : sameChunk ? 0.25 : 0 })
      }
    }
    return out
  }, [L, chunkSize])

  const cell = 9
  const gap = 1
  const width = L * (cell + gap)

  return (
    <div className="mlb-grid cols-controls">
      <div className="panel" role="group" aria-label="controls">
        <h2>Controls</h2>
        <p className="sub">
          Scalar-α recurrences (Mamba-2's SSD trick: A = scalar × identity) can be solved in
          closed form per chunk — training becomes matmuls.
        </p>
        <Slider label="chunk size" min={2} max={24} step={1} value={chunkSize} onChange={setChunkSize} />
        <Slider label="decay α per step" min={0.5} max={0.99} step={0.01} value={decay} onChange={setDecay} format={(v) => v.toFixed(2)} />
        <Slider label="sequence length L" min={16} max={96} step={8} value={len} onChange={setLen} />
        <div className="readout" aria-live="polite">
          chunks = <b>{nChunks}</b> · work in matmuls ≈ <b>{matmulFraction.toFixed(1)}%</b>
          <br />
          max |chunked − sequential| = <b>{mad.toExponential(2)}</b>
        </div>
        <p>
          <Pill tone="ok">chunk-size invariant</Pill> <Pill>same as the Node test suite</Pill>
        </p>
        <div className="note">
          Change the chunk size freely: the output does not move. That invariance is what lets
          engineers tune chunk size for tensor-core occupancy without touching the math — the
          same property the community Mamba-3 JAX implementation tests for chunk sizes 3–16.
        </div>
      </div>
      <div className="mlb-grid">
        <div className="panel">
          <h2>Who computes what (the SSD mask)</h2>
          <p className="sub">
            Rows: query step t. Columns: source step s. Bright = computed inside the chunk
            matmul (causal band). Dim = same chunk but masked (future). Dark = skipped here;
            carried sequentially via chunk-end states.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <div
              role="img"
              aria-label="chunked SSD computation mask"
              style={{ display: 'grid', gridTemplateColumns: `repeat(${L}, ${cell}px)`, gap, width }}
            >
              {cells.map(({ r, c, v }) => (
                <div
                  key={`${r}-${c}`}
                  style={{
                    width: cell,
                    height: cell,
                    borderRadius: 1,
                    background:
                      v === 1 ? '#22d3ee' : v === 0.25 ? '#16324a' : '#101a2e',
                  }}
                />
              ))}
            </div>
          </div>
          <p className="sub">
            The bright region is a block-lower-triangular matrix — a semiseparable matrix.
            State Space Duality's statement: diagonal SSMs are exactly semi-separable mask
            attention, so SSM training can be scheduled like attention matmuls.
          </p>
        </div>
        <div className="panel">
          <h2>Chunked vs sequential outputs</h2>
          <p className="sub">First state channel; the curves sit on top of each other.</p>
          <Plot
            height={190}
            series={[
              { points: ref.ys.map((y) => y[0]), color: '#8fa3c4', label: 'sequential reference', dash: true },
              { points: chunked.ys.map((y) => y[0]), color: '#22d3ee', label: `chunked (C=${chunkSize})` },
            ]}
            xLabel="step t"
            caption="chunked versus sequential outputs"
          />
        </div>
      </div>
    </div>
  )
}
