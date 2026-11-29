import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { pct, points } from '../components/format'
import { COMPONENTS, nameOf, SHORT, type ComponentId } from '../components/info'
import { box, poly, projector } from './iso'
import { useTween } from './useTween'

// Floor positions, in grid units: attention lane at the back, feedforward lane at the front.
const AT: Record<ComponentId, [number, number]> = {
  embed_lookup: [-3.45, 0],
  ln: [-2.2, 0],
  attn_proj: [-0.9, -1.4],
  rope: [0.4, -1.4],
  attn_core: [1.7, -1.4],
  mlp: [0.4, 1.4],
  out_proj: [3.05, 0],
  loss: [4.3, 0],
}

const WIRES: [number, number][][] = [
  [AT.embed_lookup, AT.ln],
  [AT.ln, [-1.55, -1.4], AT.attn_proj, AT.rope, AT.attn_core, [2.4, -1.4], AT.out_proj],
  [AT.ln, [-1.55, 1.4], AT.mlp, [2.4, 1.4], AT.out_proj],
  [AT.out_proj, AT.loss],
]

const HOME = 18
const HALF = 0.42

export interface SceneProps {
  energy: Record<ComponentId, number>
  compute: Record<ComponentId, number>
  memory: Record<ComponentId, boolean>
  /** Measured baseline energy, drawn as a dashed outline when the scene shows a change. */
  ghost?: Record<ComponentId, number>
  /** A swapped model has no reported compute shares, so draw energy alone. */
  energyOnly?: boolean
  selected: ComponentId
  select: (id: ComponentId) => void
  /** Selecting the already-selected part opens it up. */
  open?: () => void
}

export function Scene({ energy, compute, memory, ghost, energyOnly, selected, select, open }: SceneProps) {
  const host = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; yaw: number }>(undefined)
  const [width, setWidth] = useState(900)
  const [yaw, setYaw] = useState(HOME)

  useEffect(() => {
    const el = host.current!
    const watch = new ResizeObserver(([e]) => setWidth(Math.max(660, e.contentRect.width)))
    watch.observe(el)
    return () => watch.disconnect()
  }, [])

  const ids = COMPONENTS.map((c) => c.id)
  const max = Math.max(...ids.flatMap((id) => [energy[id], compute[id], ghost?.[id] ?? 0]))
  const unit = width / 10.2
  const tall = Math.min(190, unit * 1.9)
  const height = Math.round(unit * 3.9 + tall + 50)
  const p = projector(yaw, unit, width / 2 - unit * 0.4, height / 2 + tall * 0.32)
  const h = (share: number) => Math.max(2, (share / max) * tall)
  const sizes = useTween([...ids.map((id) => h(energy[id])), ...ids.map((id) => h(compute[id]))])

  const order = [...ids].sort((a, b) => p.depth(...AT[a]) - p.depth(...AT[b]))
  const worst = ids.reduce((a, b) => (energy[b] - compute[b] > energy[a] - compute[a] ? b : a))
  const turn = (d: number) => setYaw((v) => Math.max(-40, Math.min(40, v + d)))

  const down = (e: PointerEvent) => (drag.current = { x: e.clientX, yaw })
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const d = drag.current
    if (!d || !e.buttons) return
    const dx = e.clientX - d.x
    if (Math.abs(dx) < 5) return
    e.currentTarget.setPointerCapture(e.pointerId)
    setYaw(Math.max(-40, Math.min(40, d.yaw + dx * 0.25)))
  }

  return (
    <figure className="scene">
      <div className="scene-scroll" ref={host} tabIndex={0} role="region" aria-label="3D model of one forward and backward pass">
        <svg width={width} height={height} onPointerDown={down} onPointerMove={move} onPointerUp={() => (drag.current = undefined)}>
          <g className="floor" aria-hidden="true">
            {Array.from({ length: 11 }, (_, i) => i - 4.7).map((x) => (
              <polyline key={`x${x}`} points={poly([p.at(x * 0.85, -2.2), p.at(x * 0.85, 2.2)])} />
            ))}
            {Array.from({ length: 6 }, (_, i) => i - 2.5).map((y) => (
              <polyline key={`y${y}`} points={poly([p.at(-4.25, y * 0.88), p.at(4.75, y * 0.88)])} />
            ))}
          </g>
          <g aria-hidden="true">
            {WIRES.map((w, i) => {
              const d = `M${w.map((v) => p.at(...v).map((n) => n.toFixed(1)).join(' ')).join(' L')}`
              return (
                <g key={i}>
                  <path className="wire" d={d} />
                  <circle className="packet" r="4">
                    <animateMotion dur={`${1.4 + w.length * 0.45}s`} repeatCount="indefinite" path={d} />
                  </circle>
                </g>
              )
            })}
          </g>
          {order.map((id) => {
            const i = ids.indexOf(id)
            const [x, y] = AT[id]
            const on = selected === id
            const lift = on ? 14 : 0
            const slab = box(p, x, y, HALF, lift, lift + 10)
            // Energy stands left of compute at every angle the scene allows.
            const columns = [
              { kind: 'energy', cx: x - 0.17, size: sizes[i] },
              { kind: 'compute', cx: x + 0.17, size: sizes[ids.length + i] },
            ].slice(0, energyOnly ? 1 : 2)
            return (
              <g
                key={id}
                className={`tile${on ? ' on' : ''}${memory[id] ? ' memory' : ''}`}
                role="button"
                tabIndex={0}
                aria-pressed={on}
                aria-label={`${nameOf(id)}: energy ${pct(energy[id])}${
                  energyOnly ? '' : `, compute ${pct(compute[id])}, ${memory[id] ? 'memory' : 'compute'}-bound`
                }`}
                onClick={() => (on && open ? open() : select(id))}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    if (on && open) open()
                    else select(id)
                  }
                }}
              >
                {on && <polygon className="shadow" points={box(p, x, y, HALF, 0, 0).top} />}
                {slab.sides.map((s, k) => (
                  <g key={k}>
                    <polygon className="slab-side" points={s.points} />
                    <polygon fill="#000" opacity={s.shade * 0.22} points={s.points} />
                  </g>
                ))}
                <polygon className="slab-top" points={slab.top} />
                {columns.map((c) => {
                  const b = box(p, c.cx, y, 0.13, lift + 10, lift + 10 + c.size)
                  return (
                    <g key={c.kind} className={c.kind}>
                      {b.sides.map((s, k) => (
                        <g key={k}>
                          <polygon className="face" points={s.points} />
                          <polygon fill="#000" opacity={0.12 + s.shade * 0.3} points={s.points} />
                        </g>
                      ))}
                      <polygon className="face" points={b.top} />
                      <polygon fill="#fff" opacity="0.18" points={b.top} />
                    </g>
                  )
                })}
                {ghost && Math.abs(ghost[id] - energy[id]) > 1e-6 && (
                  <g className="ghost">
                    {box(p, x - 0.17, y, 0.13, lift + 10, lift + 10 + h(ghost[id])).sides.map((s, k) => (
                      <polygon key={k} points={s.points} />
                    ))}
                    <polygon points={box(p, x - 0.17, y, 0.13, lift + 10, lift + 10 + h(ghost[id])).top} />
                  </g>
                )}
              </g>
            )
          })}
          <g className="tags" aria-hidden="true">
            {ids.map((id, i) => {
              const [x, y] = AT[id]
              const [lx, ly] = p.at(x, y + HALF)
              const [tx, ty] = p.at(x, y, Math.max(sizes[i], sizes[ids.length + i]) + (selected === id ? 24 : 10))
              return (
                <g key={id}>
                  <text className={selected === id ? 'name on' : 'name'} x={lx} y={ly + 19}>
                    {SHORT[id] ?? nameOf(id)}
                  </text>
                  {selected === id && open && (
                    <text className="hand" x={tx} y={ty - 40}>
                      click again to open it up
                    </text>
                  )}
                  {selected === id && (
                    <text className="value" x={tx} y={ty - 14}>
                      {pct(energy[id])} energy{energyOnly ? ' after the swap' : `, ${pct(compute[id])} compute`}
                    </text>
                  )}
                  {!energyOnly && id === worst && selected !== id && energy[id] > compute[id] && (
                    <text className="hand" x={tx} y={ty - 14}>
                      most waste, {points(energy[id] - compute[id])}
                    </text>
                  )}
                </g>
              )
            })}
          </g>
        </svg>
      </div>
      <figcaption>
        <ul className="legend">
          <li>
            <i className="energy" /> Energy share
          </li>
          {!energyOnly && (
            <li>
              <i className="compute" /> Compute share
            </li>
          )}
          <li>
            <i className="dashed" /> Dashed tile: memory-bound before any change
          </li>
          {ghost && (
            <li>
              <i className="dashed ghostkey" /> Dashed column: measured baseline
            </li>
          )}
        </ul>
        <div className="turn">
          <span className="hand">drag to turn it</span>
          <button type="button" onClick={() => turn(-10)} aria-label="Turn left">
            ←
          </button>
          <button type="button" onClick={() => setYaw(HOME)}>
            Reset view
          </button>
          <button type="button" onClick={() => turn(10)} aria-label="Turn right">
            →
          </button>
        </div>
      </figcaption>
    </figure>
  )
}
