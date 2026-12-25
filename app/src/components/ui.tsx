/**
 * ui.tsx — small shared MambaLab components: labeled slider, segmented control,
 * canvas line plot, pills. Dependency-free besides React.
 */
import { useEffect, useRef } from 'react'
import { type ReactNode } from 'react'

export function Slider(props: {
  label: string
  min: number
  max: number
  step: number
  value: number
  onChange: (v: number) => void
  format?: (v: number) => string
  id?: string
}) {
  const id = props.id ?? `ctl-${props.label.replace(/\W+/g, '-').toLowerCase()}`
  return (
    <div className="ctl">
      <label htmlFor={id}>
        <span>{props.label}</span>
        <output aria-live="off">{props.format ? props.format(props.value) : props.value}</output>
      </label>
      <input
        id={id}
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
    </div>
  )
}

export function Segmented<T extends string>(props: {
  options: { value: T; label: string }[]
  value: T
  onChange: (v: T) => void
  ariaLabel: string
}) {
  return (
    <div className="seg" role="group" aria-label={props.ariaLabel}>
      {props.options.map((o) => (
        <button key={o.value} aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export type Series = { points: number[]; color: string; label: string; dash?: boolean }

/** Canvas line plot with axes + legend; responsive, DPR-aware. */
export function Plot(props: {
  series: Series[]
  height?: number
  yMin?: number
  yMax?: number
  xLabel?: string
  markers?: { x: number; y: number; color: string }[]
  caption?: string
}) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const height = props.height ?? 220

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    const width = canvas.clientWidth || 600
    canvas.width = Math.round(width * dpr)
    canvas.height = Math.round(height * dpr)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)

    const padL = 42
    const padR = 12
    const padT = 12
    const padB = 26
    const plotW = width - padL - padR
    const plotH = height - padT - padB

    // bounds
    let yMin = props.yMin ?? Infinity
    let yMax = props.yMax ?? -Infinity
    if (props.yMin === undefined || props.yMax === undefined) {
      for (const s of props.series) {
        for (const v of s.points) {
          if (props.yMin === undefined && v < yMin) yMin = v
          if (props.yMax === undefined && v > yMax) yMax = v
        }
      }
      if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1 }
      if (yMax - yMin < 1e-9) { yMax = yMin + 1 }
      const pad = (yMax - yMin) * 0.08
      yMin -= pad
      yMax += pad
    }
    const maxLen = Math.max(2, ...props.series.map((s) => s.points.length))
    const x = (i: number) => padL + (i / (maxLen - 1)) * plotW
    const y = (v: number) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH

    // grid + y ticks
    ctx.strokeStyle = '#1d2b4d'
    ctx.fillStyle = '#8fa3c4'
    ctx.font = '10px ui-monospace, Menlo, monospace'
    ctx.lineWidth = 1
    for (let g = 0; g <= 4; g++) {
      const gy = padT + (g / 4) * plotH
      ctx.beginPath()
      ctx.moveTo(padL, gy)
      ctx.lineTo(width - padR, gy)
      ctx.stroke()
      const val = yMax - (g / 4) * (yMax - yMin)
      ctx.fillText(val.toPrecision(3), 4, gy + 3)
    }
    // axes
    ctx.strokeStyle = '#33507e'
    ctx.beginPath()
    ctx.moveTo(padL, padT)
    ctx.lineTo(padL, padT + plotH)
    ctx.lineTo(width - padR, padT + plotH)
    ctx.stroke()
    if (props.xLabel) {
      ctx.fillStyle = '#8fa3c4'
      ctx.fillText(props.xLabel, padL, height - 6)
    }

    // series
    for (const s of props.series) {
      ctx.strokeStyle = s.color
      ctx.lineWidth = 1.8
      ctx.setLineDash(s.dash ? [5, 4] : [])
      ctx.beginPath()
      s.points.forEach((v, i) => {
        const px = x(i)
        const py = y(v)
        if (i === 0) ctx.moveTo(px, py)
        else ctx.lineTo(px, py)
      })
      ctx.stroke()
      ctx.setLineDash([])
    }

    // markers
    for (const m of props.markers ?? []) {
      ctx.fillStyle = m.color
      ctx.beginPath()
      ctx.arc(x(m.x), y(m.y), 3.5, 0, Math.PI * 2)
      ctx.fill()
      ctx.strokeStyle = '#0b1220'
      ctx.lineWidth = 1
      ctx.stroke()
    }
  }, [props.series, props.markers, props.yMin, props.yMax, props.xLabel, height])

  return (
    <figure style={{ margin: 0 }}>
      <canvas ref={ref} className="plot" style={{ height }} role="img" aria-label={props.caption ?? 'line plot'} />
      <figcaption className="legend">
        {props.series.map((s) => (
          <span key={s.label}>
            <span className="sw" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </figcaption>
    </figure>
  )
}

export function Pill(props: { tone?: 'ok' | 'warn' | 'bad'; children: ReactNode }) {
  return <span className={`pill ${props.tone ?? ''}`}>{props.children}</span>
}
