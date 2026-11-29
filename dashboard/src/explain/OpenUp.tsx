import { nameOf, type ComponentId } from '../components/info'
import type { Config } from '../data/types'
import { box, projector } from '../scene/iso'
import { operations, short, size } from './ops'

const STEP = 150

/** The selected component taken apart: one block per tensor, taller when it holds more values.
 * Packets travel the wire up to the current operation. */
export function OpenUp({ id, config, at: wanted, setAt }: { id: ComponentId; config: Config; at: number; setAt: (i: number) => void }) {
  const ops = operations(id, config)
  // The step can outrun a shorter component for one render while the parent resets it.
  const at = Math.max(0, Math.min(Number(wanted) || 0, ops.length - 1))
  const logs = ops.map((o) => Math.log10(size(o.shape) + 1))
  const top = Math.max(...logs)
  const width = ops.length * STEP + 30
  const p = projector(24, 56, 0, 230)
  const x = (i: number) => 70 + i * STEP

  return (
    <div className="openup" aria-label={`Inside ${nameOf(id)}`}>
      <div className="scroll">
        <div className="chain" style={{ width }}>
          <svg width={width} height="280" aria-hidden="true">
            <line className="wire" x1={x(0)} y1="230" x2={x(ops.length - 1)} y2="230" />
            <line className="wire done" x1={x(0)} y1="230" x2={x(at)} y2="230" />
            {at > 0 && (
              <circle className="packet" r="5" cy="230">
                <animate attributeName="cx" from={x(0)} to={x(at)} dur="0.9s" repeatCount="indefinite" />
              </circle>
            )}
            {ops.map((o, i) => {
              const tall = 8 + (logs[i] / top) ** 3 * 150
              const here = {
                ...p,
                at: (u: number, v: number, z?: number): [number, number] => {
                  const [sx, sy] = p.at(u, v, z)
                  return [sx + x(i), sy]
                },
              }
              const b = box(here, 0, 0, 0.5, 0, tall)
              return (
                <g key={o.name} className={i === at ? 'block on' : i < at ? 'block done' : 'block'} onClick={() => setAt(i)}>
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
                <button type="button" aria-pressed={i === at} onClick={() => setAt(i)}>
                  <strong>{o.name}</strong>
                  <span>{short(size(o.shape))} values</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </div>
  )
}
