import { useEffect, useState } from 'react'
import { nameOf, type ComponentId } from '../components/info'
import type { Config } from '../data/types'
import { box, projector } from '../scene/iso'
import { operations, short, size } from './ops'

const STEP = 150

/** The selected component taken apart: one block per tensor, taller when it holds more values. */
export function OpenUp({ id, config }: { id: ComponentId; config: Config }) {
  const ops = operations(id, config)
  const [at, setAt] = useState(0)
  const [playing, setPlaying] = useState(false)
  const op = ops[Math.min(at, ops.length - 1)]

  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => (at < ops.length - 1 ? setAt(at + 1) : setPlaying(false)), 1400)
    return () => clearTimeout(t)
  }, [playing, at, ops.length])

  const logs = ops.map((o) => Math.log10(size(o.shape) + 1))
  const top = Math.max(...logs)
  const width = ops.length * STEP + 30
  const p = projector(24, 56, 0, 190)

  return (
    <section className="openup" aria-label={`Inside ${nameOf(id)}`}>
      <div className="openup-head">
        <h2>Inside {nameOf(id).toLowerCase()}</h2>
        <button
          type="button"
          className="link"
          onClick={() => {
            if (!playing) setAt(0)
            setPlaying(!playing)
          }}
        >
          {playing ? 'Pause' : 'Run the operations'}
        </button>
      </div>
      <div className="scroll">
        <div className="chain" style={{ width }}>
          <svg width={width} height="240" aria-hidden="true">
            <line className="wire" x1="40" y1="190" x2={width - 70} y2="190" />
            {ops.map((o, i) => {
              const tall = 8 + (logs[i] / top) ** 3 * 130
              // Each block gets its own projector origin so the row stays level.
              const here = { ...p, at: (x: number, y: number, z?: number): [number, number] => {
                const [sx, sy] = p.at(x, y, z)
                return [sx + 70 + i * STEP, sy]
              } }
              const b = box(here, 0, 0, 0.5, 0, tall)
              return (
                <g key={o.name} className={i === at ? 'block on' : 'block'} onClick={() => (setAt(i), setPlaying(false))}>
                  {b.sides.map((s, k) => (
                    <g key={k}>
                      <polygon className="face" points={s.points} />
                      <polygon fill="#000" opacity={0.08 + s.shade * 0.25} points={s.points} />
                    </g>
                  ))}
                  <polygon className="face" points={b.top} />
                </g>
              )
            })}
          </svg>
          <ol>
            {ops.map((o, i) => (
              <li key={o.name} style={{ width: STEP }}>
                <button type="button" aria-pressed={i === at} onClick={() => (setAt(i), setPlaying(false))}>
                  <strong>{o.name}</strong>
                  <span>{short(size(o.shape))} values</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>
      <div className="opnote" aria-live="polite">
        <p>
          <strong>{op.name}.</strong> {op.note}
        </p>
        <p className="muted">
          Shape {op.shape.map((n) => n.toLocaleString('en')).join(' × ')} ({op.axes}).
        </p>
      </div>
      <p className="muted">
        Forward pass shown. The measurement covers forward and backward. Block height grows with the number of values, on a
        compressed scale.
      </p>
    </section>
  )
}
