import { useEffect, useRef, useState, type ReactNode } from 'react'
import { pct, points } from '../components/format'
import { nameOf, type ComponentId } from '../components/info'
import type { Config } from '../data/types'

// One training step drawn as tensors, in the manner of an interactive transformer explainer:
// each row is one token's vector, each region is one measured component.
const W = 1340
const H = 590
const ROWS = 6
const mid = (i: number) => 192 + i * 28
const up = (i: number) => 72 + i * 30
const low = (i: number) => 350 + i * 28

type Box = [number, number, number, number]
const REGION: Record<ComponentId, Box> = {
  embed_lookup: [66, 172, 92, 176],
  ln: [196, 172, 72, 176],
  attn_proj: [300, 44, 150, 196],
  rope: [478, 44, 104, 196],
  attn_core: [610, 44, 250, 196],
  mlp: [300, 322, 520, 196],
  out_proj: [940, 172, 220, 176],
  loss: [1188, 172, 130, 176],
}
const SUM: [number, number] = [902, 304]

const curve = (x1: number, y1: number, x2: number, y2: number) => {
  const m = (x1 + x2) / 2
  return `M${x1} ${y1} C${m} ${y1} ${m} ${y2} ${x2} ${y2}`
}

/** One vector per token: a strip divided into cells. */
function Strips({ x, w, y, tone }: { x: number; w: number; y: (i: number) => number; tone: string }) {
  return (
    <>
      {Array.from({ length: ROWS }, (_, i) => (
        <rect key={i} className={`strip ${tone}`} x={x} y={y(i) - 7} width={w} height="14" />
      ))}
    </>
  )
}

interface Props {
  config: Config
  energy: Record<ComponentId, number>
  base: Record<ComponentId, number>
  compute: Record<ComponentId, number>
  memory: Record<ComponentId, boolean>
  showCompute: boolean
  changed?: ComponentId
  selected: ComponentId
  select: (id: ComponentId) => void
  open: () => void
}

export function Diagram({ config, energy, base, compute, memory, showCompute, changed, selected, select, open }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(W)
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(Math.max(W, e.contentRect.width)))
    watch.observe(host.current!)
    return () => watch.disconnect()
  }, [])

  const ids = Object.keys(REGION) as ComponentId[]
  const waste = (id: ComponentId) => energy[id] - compute[id]
  const top = Math.max(...ids.map((id) => Math.abs(waste(id))))
  const tint = (id: ComponentId) => {
    if (!showCompute) return 'transparent'
    const a = (0.05 + 0.32 * Math.abs(waste(id)) / top).toFixed(3)
    return waste(id) > 0 ? `rgba(179, 38, 30, ${a})` : `rgba(47, 79, 176, ${a})`
  }

  // Ribbons: one curve per token between consecutive tensors.
  const rows = Array.from({ length: ROWS }, (_, i) => i)
  const ribbons = [
    ...rows.map((i) => curve(158, mid(i), 206, mid(i))),
    ...rows.map((i) => curve(258, mid(i), 310, up(i))),
    ...rows.map((i) => curve(258, mid(i), 310, low(i))),
    ...rows.map((i) => curve(440, up(i), 488, up(i))),
    ...rows.map((i) => curve(572, up(i), 620, 72 + i * 24 + 12)),
    ...rows.map((i) => curve(840, up(i), SUM[0] - 10, SUM[1])),
    ...rows.map((i) => curve(810, low(i), SUM[0] - 10, SUM[1])),
    ...rows.map((i) => curve(SUM[0] + 10, SUM[1], 950, mid(i))),
    ...rows.map((i) => curve(1150, mid(i), 1198, mid(i))),
  ]

  const region = (id: ComponentId, art: ReactNode) => {
    const [x, y, w, h] = REGION[id]
    const on = selected === id
    const below = y + h + 18
    return (
      <g
        key={id}
        className={`region${on ? ' on' : ''}${memory[id] ? ' memory' : ''}${changed === id ? ' changed' : ''}`}
        role="button"
        tabIndex={0}
        aria-pressed={on}
        aria-label={`${nameOf(id)}: energy ${pct(energy[id])}${showCompute ? `, compute ${pct(compute[id])}, waste ${points(waste(id))}` : ''}`}
        onClick={() => (on ? open() : select(id))}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            if (on) open()
            else select(id)
          }
        }}
      >
        <rect className="area" x={x} y={y} width={w} height={h} rx="10" style={{ fill: tint(id) }} />
        <text className="rname" x={x + w / 2} y={y - 8}>
          {nameOf(id)}
        </text>
        {art}
        <text className="metric" x={x + w / 2} y={below}>
          {showCompute ? (
            <tspan className={waste(id) > 0 ? 'hot' : 'cool'}>{points(waste(id))} waste</tspan>
          ) : (
            <tspan className="hot">{pct(energy[id])} now</tspan>
          )}
        </text>
        <text className="metric small" x={x + w / 2} y={below + 17}>
          {showCompute ? `${pct(energy[id])} energy` : `was ${pct(base[id])}`}
        </text>
        {showCompute && (
          <text className="metric small" x={x + w / 2} y={below + 34}>
            {pct(compute[id])} compute
          </text>
        )}
      </g>
    )
  }

  const hd = config.d_model / config.heads
  return (
    <div className="diagram-scroll" ref={host} tabIndex={0} role="region" aria-label="Model diagram">
      <svg className="diagram" width={width} height={(H * width) / W} viewBox={`0 0 ${W} ${H}`}>
        <defs>
          <pattern id="cells" width="6" height="14" patternUnits="userSpaceOnUse">
            <path d="M6 0 V14" stroke="rgba(15,16,18,0.18)" strokeWidth="1" />
          </pattern>
          <pattern id="masked" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <path d="M0 0 V6" stroke="rgba(15,16,18,0.25)" strokeWidth="1" />
          </pattern>
        </defs>

        <text className="group" x="66" y="18">
          Embedding
        </text>
        <rect className="frame" x="184" y="26" width="742" height="550" rx="16" />
        <text className="group" x="196" y="18">
          Transformer block × {config.layers}, parallel attention and feedforward
        </text>
        <text className="group" x="940" y="18">
          Output
        </text>

        {ribbons.map((d, i) => (
          <path key={i} className="ribbon" d={d} />
        ))}
        <path className="ribbon residual" d={`M258 ${SUM[1]} H${SUM[0] - 12}`} />
        <circle className="sum" cx={SUM[0]} cy={SUM[1]} r="11" />
        <path className="sum-mark" d={`M${SUM[0] - 5} ${SUM[1]} h10 M${SUM[0]} ${SUM[1] - 5} v10`} />

        {rows.map((i) => (
          <text key={i} className="token" x="58" y={mid(i) + 5}>
            t{i + 1}
          </text>
        ))}

        {region('embed_lookup', <Strips x={76} w={72} y={mid} tone="plain" />)}
        {region('ln', <Strips x={206} w={52} y={mid} tone="plain" />)}
        {region(
          'attn_proj',
          <>
            {(['Q', 'K', 'V'] as const).map((l, k) => (
              <g key={l}>
                <text className="axis-label" x={329 + k * 46} y="62">
                  {l}
                </text>
                <Strips x={310 + k * 46} w={38} y={up} tone={l.toLowerCase()} />
              </g>
            ))}
          </>,
        )}
        {region(
          'rope',
          <>
            {(['Q', 'K'] as const).map((l, k) => (
              <g key={l}>
                <text className="axis-label" x={507 + k * 46} y="62">
                  {l}
                </text>
                <Strips x={488 + k * 46} w={38} y={up} tone={l.toLowerCase()} />
              </g>
            ))}
            <path className="turn-mark" d="M520 228 a10 10 0 1 1 10 -10" />
          </>,
        )}
        {region(
          'attn_core',
          <>
            {rows.flatMap((i) =>
              rows.map((j) => (
                <rect
                  key={`${i}-${j}`}
                  className={j > i ? 'cell masked' : 'cell'}
                  x={620 + j * 24}
                  y={72 + i * 24}
                  width="22"
                  height="22"
                />
              )),
            )}
            <text className="axis-label" x="692" y="232">
              {config.seq_len.toLocaleString('en')} × {config.seq_len.toLocaleString('en')} scores per head
            </text>
            <Strips x={790} w={50} y={up} tone="v" />
            <text className="axis-label" x="815" y="62">
              out
            </text>
          </>,
        )}
        {region(
          'mlp',
          <>
            <Strips x={310} w={40} y={low} tone="plain" />
            <Strips x={372} w={190} y={low} tone="wide" />
            <Strips x={580} w={190} y={low} tone="gelu" />
            <Strips x={770} w={40} y={low} tone="plain" />
            <text className="axis-label" x="467" y="340">
              {config.d_model.toLocaleString('en')} to {(4 * config.d_model).toLocaleString('en')}
            </text>
            <text className="axis-label" x="675" y="340">
              GELU, back to {config.d_model.toLocaleString('en')}
            </text>
          </>,
        )}
        {region(
          'out_proj',
          <>
            <Strips x={950} w={40} y={mid} tone="plain" />
            <Strips x={1004} w={146} y={mid} tone="wide" />
          </>,
        )}
        {region(
          'loss',
          <>
            {rows.map((i) => (
              <g key={i}>
                <rect className="strip plain" x="1198" y={mid(i) - 7} width="60" height="14" />
                <rect className="pick" x={1198 + ((i * 17) % 52)} y={mid(i) - 7} width="8" height="14" />
              </g>
            ))}
            <circle className="scalar" cx="1290" cy={mid(2) + 14} r="14" />
            <text className="axis-label" x="1290" y={mid(2) + 19}>
              L
            </text>
          </>,
        )}
      </svg>
      <p className="diagram-note">
        Six of {config.seq_len.toLocaleString('en')} tokens shown. The dashed line is the residual stream. Each strip is one token’s vector of{' '}
        {config.d_model.toLocaleString('en')} values ({config.heads} heads of {hd}); the output projection writes {config.vocab.toLocaleString('en')} logits per token. Shapes follow{' '}
        {config.id}; cell patterns are schematic, not real weights.
      </p>
    </div>
  )
}
