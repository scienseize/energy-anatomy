import { useEffect, useRef, useState } from 'react'
import { pct, points } from '../components/format'
import { nameOf, SHORT, type ComponentId } from '../components/info'

// Column and lane of each part: the attention path on top, the feedforward path below.
const PLACE: Record<ComponentId, [number, 'u' | 'm' | 'l']> = {
  embed_lookup: [0, 'm'],
  ln: [1, 'm'],
  attn_proj: [2.1, 'u'],
  rope: [3.1, 'u'],
  attn_core: [4.1, 'u'],
  mlp: [3.1, 'l'],
  out_proj: [5.75, 'm'],
  loss: [6.75, 'm'],
}
const LANE = { u: 142, m: 266, l: 390 }
const NH = 164
const BAR = 72
const H = 490

interface Props {
  layers: number
  energy: Record<ComponentId, number>
  base: Record<ComponentId, number>
  compute: Record<ComponentId, number>
  memory: Record<ComponentId, boolean>
  /** False while a measured swap is shown: the study reports no compute shares for swapped models. */
  showCompute: boolean
  changed?: ComponentId
  selected: ComponentId
  select: (id: ComponentId) => void
  open: () => void
}

const bez = (x1: number, y1: number, x2: number, y2: number) => {
  const m = (x1 + x2) / 2
  return `M${x1} ${y1} C${m} ${y1} ${m} ${y2} ${x2} ${y2}`
}

/** The model as a left-to-right flow of cards, joined by the hidden state. */
export function Flow({ layers, energy, base, compute, memory, showCompute, changed, selected, select, open }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(1000)
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(Math.max(1180, e.contentRect.width)))
    watch.observe(host.current!)
    return () => watch.disconnect()
  }, [])

  const colW = (width - 40) / 7.75
  const nw = Math.min(150, colW * 0.8)
  const cx = (id: ComponentId) => 20 + colW * (PLACE[id][0] + 0.5)
  const cy = (id: ComponentId) => LANE[PLACE[id][1]]
  const L = (id: ComponentId) => cx(id) - nw / 2
  const R = (id: ComponentId) => cx(id) + nw / 2
  const sumX = (R('attn_core') + L('out_proj')) / 2 + 8
  const ids = Object.keys(PLACE) as ComponentId[]
  const max = Math.max(...ids.flatMap((id) => [energy[id], base[id], showCompute ? compute[id] : 0]))
  const h = (v: number) => Math.max(2, (v / max) * BAR)

  const edges = [
    bez(R('embed_lookup'), LANE.m, L('ln'), LANE.m),
    bez(R('ln'), LANE.m, L('attn_proj'), LANE.u),
    bez(R('attn_proj'), LANE.u, L('rope'), LANE.u),
    bez(R('rope'), LANE.u, L('attn_core'), LANE.u),
    bez(R('attn_core'), LANE.u, sumX - 12, LANE.m),
    bez(R('ln'), LANE.m, L('mlp'), LANE.l),
    bez(R('mlp'), LANE.l, sumX - 12, LANE.m),
    `M${R('ln')} ${LANE.m} H${sumX - 12}`,
    bez(sumX + 12, LANE.m, L('out_proj'), LANE.m),
    bez(R('out_proj'), LANE.m, L('loss'), LANE.m),
  ]
  const frame = L('attn_proj') - 26

  return (
    <div className="flow-scroll" ref={host} tabIndex={0} role="region" aria-label="Model flow">
      <div className="flow" style={{ width, height: H }}>
        <svg width={width} height={H} aria-hidden="true">
          <rect className="block-frame" x={frame} y="12" width={sumX + 30 - frame} height={H - 20} rx="16" />
          <text className="frame-label" x={frame + 16} y="38">
            Decoder block × {layers}
          </text>
          <text className="frame-label" x={frame + 16} y={LANE.m - 16}>
            residual stream
          </text>
          {edges.map((d, i) => (
            <g key={i}>
              <path className="ribbon" d={d} />
              <path className="current" d={d} />
            </g>
          ))}
          <circle className="sum" cx={sumX} cy={LANE.m} r="12" />
          <path className="sum-mark" d={`M${sumX - 6} ${LANE.m} h12 M${sumX} ${LANE.m - 6} v12`} />
        </svg>
        {ids.map((id) => {
          const on = selected === id
          const waste = energy[id] - compute[id]
          return (
            <button
              key={id}
              type="button"
              className={`card${on ? ' on' : ''}${memory[id] ? ' memory' : ''}${changed === id ? ' changed' : ''}`}
              style={{ left: L(id), top: cy(id) - NH / 2, width: nw, height: NH }}
              aria-pressed={on}
              aria-label={`${nameOf(id)}: energy ${pct(energy[id])}${showCompute ? `, compute ${pct(compute[id])}` : ''}${
                memory[id] ? ', memory-bound' : ''
              }`}
              onClick={() => (on ? open() : select(id))}
            >
              <span className="card-name">{SHORT[id] ?? nameOf(id)}</span>
              <span className="bars">
                <span className="col">
                  <b>{pct(energy[id])}</b>
                  <span className="pillar">
                    {Math.abs(base[id] - energy[id]) > 1e-9 && <i className="was" style={{ height: h(base[id]) }} />}
                    <i className="energy" style={{ height: h(energy[id]) }} />
                  </span>
                </span>
                {showCompute && (
                  <span className="col">
                    <b>{pct(compute[id])}</b>
                    <span className="pillar">
                      <i className="compute" style={{ height: h(compute[id]) }} />
                    </span>
                  </span>
                )}
              </span>
              {showCompute && <span className={waste > 0 ? 'chip hot' : 'chip'}>{points(waste)}</span>}
            </button>
          )
        })}
      </div>
    </div>
  )
}
