/**
 * StateflowDefender — the 3D simulation game (React Three Fiber + drei).
 *
 * You are the state of a selective SSM. Tokens stream toward your core:
 * cyan SIGNAL tokens carry value you want to keep, rose NOISE tokens corrupt
 * you. Two SSM-flavored controls decide your fate each round:
 *   • Δ (step size)  → how strongly new accepted tokens hit the state, and how
 *                      fast the old state decays: h = α·h + Δ·accepted·value,
 *                      with α = exp(−Δ·a).
 *   • gate           → selectivity: tokens with strength below the gate are
 *                      ignored (the S6 policy idea, gamified).
 * At the end of a round the core must report the retained signal sum — noise
 * you accepted pollutes it, signals you dropped are lost. Score = accuracy.
 * All math runs in a plain ref; the canvas only visualizes.
 */
import { useMemo, useRef, useState, useCallback, Suspense } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { Button, Slider, Badge } from '../components/shadcn'
import { markLab, recordGameScore } from '../lib/tracker-core'

type Phase = 'brief' | 'run' | 'reveal' | 'done'

interface Token {
  id: number
  x: number
  value: number
  strength: number
  isSignal: boolean
  accepted: boolean
  consumed: boolean
}

const TRACK_LEN = 9
const TOKENS_PER_ROUND = 14

function newRound(round: number): Token[] {
  const noiseFraction = Math.min(0.55, 0.25 + round * 0.06)
  const tokens: Token[] = []
  for (let i = 0; i < TOKENS_PER_ROUND; i++) {
    const isSignal = Math.random() > noiseFraction
    tokens.push({
      id: i,
      x: TRACK_LEN + i * 1.4,
      value: isSignal ? 1 + Math.floor(Math.random() * 5) : 1 + Math.floor(Math.random() * 5),
      strength: isSignal ? 0.5 + Math.random() * 0.5 : 0.15 + Math.random() * 0.6,
      isSignal,
      accepted: false,
      consumed: false,
    })
  }
  return tokens
}

export default function Game() {
  const [phase, setPhase] = useState<Phase>('brief')
  const [round, setRound] = useState(1)
  const [tokens, setTokens] = useState<Token[]>(() => newRound(1))
  const [delta, setDelta] = useState(0.4)
  const [gate, setGate] = useState(0.4)
  const [h, setH] = useState(0)
  const [hTraj, setHTraj] = useState<number[]>([])
  const [target, setTarget] = useState(0)
  const [score, setScore] = useState(0)
  const [totalScore, setTotalScore] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const stateRef = useRef(0)
  const trajRef = useRef<number[]>([])

  const startRound = useCallback(
    (r: number) => {
      stateRef.current = 0
      trajRef.current = []
      setH(0)
      setHTraj([])
      setTokens(newRound(r))
      setScore(0)
      setPhase('run')
    },
    [],
  )

  function onRoundEnd(finalTokens: Token[]) {
    const acceptedSum = finalTokens
      .filter((t) => t.accepted && t.isSignal)
      .reduce((s, t) => s + t.value, 0)
    const noiseAccepted = finalTokens.filter((t) => t.accepted && !t.isSignal).length
    const signalsDropped = finalTokens.filter((t) => !t.accepted && t.isSignal).length
    const finalH = stateRef.current
    const accuracy = Math.max(0, 100 - Math.abs(finalH - acceptedSum) * 22)
    setTarget(acceptedSum)
    setScore(Math.round(accuracy))
    setTotalScore((s) => s + Math.round(accuracy))
    setPhase('reveal')
    setError(
      signalsDropped > 0 && noiseAccepted > 0
        ? `${signalsDropped} signal(s) dropped AND ${noiseAccepted} noise token(s) accepted — selectivity cuts both ways.`
        : signalsDropped > 0
          ? `${signalsDropped} signal(s) slipped past the gate.`
          : noiseAccepted > 0
            ? `${noiseAccepted} noise token(s) polluted the state.`
            : null,
    )
    try {
      recordGameScore(localStorage, Math.round(accuracy))
    } catch {
      /* storage unavailable — game still works */
    }
    if (round >= 5) {
      try {
        markLab(localStorage, 'game-stateflow-defender', true)
      } catch {
        /* storage unavailable */
      }
    }
  }

  const advanceRef = useRef<((dtMs: number) => void) | null>(null)
  advanceRef.current = (dtMs: number) => {
    if (phase !== 'run') return
    const speed = dtMs * 0.004
    setTokens((prev) => {
      let changed = false
      const next = prev.map((t) => {
        if (t.consumed) return t
        const x = t.x - speed
        if (x <= 1.2) {
          changed = true
          const accept = t.strength >= gate
          const token = { ...t, x: Math.max(x, 1.0), accepted: accept, consumed: true }
          if (accept) {
            const alpha = Math.exp(-delta * 1.2)
            stateRef.current = alpha * stateRef.current + delta * t.value
          }
          trajRef.current = [...trajRef.current, stateRef.current]
          setH(stateRef.current)
          setHTraj(trajRef.current.slice(-40))
          return token
        }
        changed = true
        return { ...t, x }
      })
      if (changed && next.every((t) => t.consumed)) {
        // defer state transition out of the render loop
        setTimeout(() => onRoundEnd(next), 30)
      }
      return changed ? next : prev
    })
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Stateflow Defender</h1>
          <p className="text-sm text-muted-foreground mt-1">
            Be the hidden state. Keep the signals, gate the noise — the quadratic wall never
            had a chance.
          </p>
        </div>
        <div className="flex gap-2">
          <Badge className="border-signal text-signal">Round {Math.min(round, 5)}/5</Badge>
          <Badge className="border-ambery text-ambery">Total {totalScore}</Badge>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1fr_300px]">
        <div className="rounded-xl border overflow-hidden relative bg-[#0b1220]" style={{ height: 480 }}>
          <Canvas camera={{ position: [0, 4.2, 10], fov: 50 }} dpr={[1, 2]}>
            <color attach="background" args={['#0b1220']} />
            <ambientLight intensity={0.5} />
            <pointLight position={[6, 6, 6]} intensity={120} color="#67e8f9" />
            <pointLight position={[-6, 4, -4]} intensity={60} color="#a78bfa" />
            <Suspense fallback={null}>
              <Core position={[0, 0, 0]} h={h} />
              {tokens.map(
                (t) =>
                  !t.consumed && (
                    <TokenMesh
                      key={t.id}
                      position={[t.x, 0, 0]}
                      isSignal={t.isSignal}
                      strength={t.strength}
                    />
                  ),
              )}
              <Trackline />
              <OrbitControls enablePan={false} maxPolarAngle={Math.PI / 2.05} />
            </Suspense>
            <GameLoop onFrame={(dtMs) => advanceRef.current?.(dtMs)} />
          </Canvas>
          <div className="absolute left-4 bottom-4 right-4 pointer-events-none">
            <div className="text-xs text-muted-foreground mb-1">
              state h = {h.toFixed(2)}
            </div>
            <div className="h-2 rounded bg-secondary overflow-hidden">
              <div
                className="h-full bg-signal transition-all"
                style={{ width: `${Math.min(100, (h / 30) * 100)}%` }}
              />
            </div>
          </div>
          {phase === 'reveal' && (
            <div className="absolute inset-0 bg-black/70 flex items-center justify-center p-6">
              <div className="bg-card border rounded-xl p-6 max-w-sm text-center">
                <h2 className="text-lg font-bold mb-1">Round {round} result</h2>
                <p className="text-sm text-muted-foreground mb-1">
                  retained state h = <b>{h.toFixed(2)}</b> · true signal sum = <b>{target}</b>
                </p>
                <p className="text-3xl font-bold text-signal mb-2">{score}/100</p>
                {error && <p className="text-xs text-rose mb-2">{error}</p>}
                {round >= 5 ? (
                  <>
                    <p className="text-sm mb-3">
                      Series complete! Total score <b>{totalScore}</b>. Lab progress recorded.
                    </p>
                    <Button
                      onClick={() => {
                        setRound(1)
                        setTotalScore(0)
                        startRound(1)
                      }}
                    >
                      Play again
                    </Button>
                  </>
                ) : (
                  <Button
                    onClick={() => {
                      const r = round + 1
                      setRound(r)
                      startRound(r)
                    }}
                  >
                    Next round →
                  </Button>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border p-4 space-y-4">
            <h2 className="font-semibold text-sm">Your recurrence</h2>
            <Slider
              label="step size Δ"
              min={0.05}
              max={1}
              step={0.01}
              value={delta}
              onChange={setDelta}
              format={(v) => `${v.toFixed(2)} (α=${Math.exp(-v * 1.2).toFixed(2)})`}
            />
            <Slider
              label="gate (selectivity)"
              min={0}
              max={1}
              step={0.01}
              value={gate}
              onChange={setGate}
              format={(v) => v.toFixed(2)}
            />
            <p className="text-xs text-muted-foreground">
              h ← α·h + Δ·v for accepted tokens, α = e^(−1.2Δ). High Δ: strong writes but fast
              forgetting. Low Δ: patient memory but weak writes. The gate is your learned
              policy — tune it like S6 would.
            </p>
            {phase === 'brief' && (
              <Button className="w-full" onClick={() => startRound(round)}>
                Start round {round}
              </Button>
            )}
            {phase === 'run' && (
              <p className="text-xs text-ambery">Round running — adjust Δ and gate live!</p>
            )}
          </div>
          {hTraj.length > 1 && (
            <div className="rounded-xl border p-4">
              <h2 className="font-semibold text-sm mb-2">state trajectory</h2>
              <Sparkline points={hTraj} />
            </div>
          )}
          <div className="rounded-xl border p-4 text-sm text-muted-foreground">
            <h2 className="font-semibold text-sm mb-2 text-foreground">Concepts on display</h2>
            <ul className="list-disc pl-4 space-y-1 text-xs">
              <li>Exponential decay: α = e^(−Δ·a) — the M2 discretization, gamified.</li>
              <li>Selectivity: a per-token gate decides what enters memory (M4).</li>
              <li>Fixed state, streaming tokens: O(1) memory, no KV cache (M1).</li>
              <li>The recall check mirrors the workbook's associative-recall labs (L5).</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  )
}

function GameLoop(props: { onFrame: (dtMs: number) => void }) {
  useFrame((_, delta) => {
    props.onFrame(Math.min(delta, 0.05) * 1000)
  })
  return null
}

/** Tiny inline SVG sparkline for the state trajectory. */
function Sparkline(props: { points: number[] }) {
  const { points } = props
  const max = Math.max(1, ...points)
  const w = 240
  const h = 90
  const path = points
    .map((v, i) => `${(i / Math.max(1, points.length - 1)) * w},${h - (v / max) * (h - 8) - 4}`)
    .join(' ')
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label="state trajectory sparkline">
      <polyline points={path} fill="none" stroke="#22d3ee" strokeWidth="2" />
    </svg>
  )
}

function Core(props: { position: [number, number, number]; h: number }) {
  const ref = useRef<THREE.Mesh>(null)
  const mat = useRef<THREE.MeshStandardMaterial>(null)
  useFrame((state) => {
    const pulse = 1 + Math.min(props.h, 30) / 60
    if (ref.current) {
      ref.current.scale.setScalar(pulse)
      ref.current.rotation.y = state.clock.elapsedTime * 0.6
      ref.current.rotation.x = state.clock.elapsedTime * 0.3
    }
    if (mat.current) {
      mat.current.emissiveIntensity = 0.6 + Math.min(props.h, 30) / 12
    }
  })
  return (
    <mesh ref={ref} position={props.position}>
      <icosahedronGeometry args={[0.9, 1]} />
      <meshStandardMaterial
        ref={mat}
        color="#155e6d"
        emissive="#22d3ee"
        emissiveIntensity={0.8}
        flatShading
      />
    </mesh>
  )
}

function TokenMesh(props: { position: [number, number, number]; isSignal: boolean; strength: number }) {
  const ref = useRef<THREE.Mesh>(null)
  useFrame((state) => {
    if (ref.current) {
      ref.current.rotation.x = state.clock.elapsedTime * 1.4
      ref.current.rotation.z = state.clock.elapsedTime * 0.9
      ref.current.position.y = props.position[1] + Math.sin(state.clock.elapsedTime * 3 + props.position[0]) * 0.12
    }
  })
  const scale = 0.18 + props.strength * 0.16
  return (
    <mesh ref={ref} position={props.position}>
      <boxGeometry args={[scale, scale, scale]} />
      <meshStandardMaterial
        color={props.isSignal ? '#0e7490' : '#9f1239'}
        emissive={props.isSignal ? '#22d3ee' : '#fb7185'}
        emissiveIntensity={0.4 + props.strength}
        flatShading
      />
    </mesh>
  )
}

function Trackline() {
  return (
    <mesh position={[4.5, -1, 0]} rotation={[0, 0, Math.PI / 2]}>
      <cylinderGeometry args={[0.04, 0.04, TRACK_LEN + 5, 12]} />
      <meshStandardMaterial color="#26355a" />
    </mesh>
  )
}
