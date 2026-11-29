import { pct, points } from '../components/format'
import { COMPONENTS, nameOf, type ComponentId } from '../components/info'
import type { ViewProps } from './types'

const W = 132
const H = 86

// Node positions on a 776 x 470 canvas. Layer norm appears at all three of its places.
const NODES: { id: ComponentId; x: number; y: number }[] = [
  { id: 'embed_lookup', x: 6, y: 125 },
  { id: 'ln', x: 166, y: 40 },
  { id: 'attn_proj', x: 312, y: 40 },
  { id: 'rope', x: 458, y: 40 },
  { id: 'attn_core', x: 604, y: 40 },
  { id: 'ln', x: 312, y: 210 },
  { id: 'mlp', x: 458, y: 210 },
  { id: 'ln', x: 166, y: 365 },
  { id: 'out_proj', x: 385, y: 365 },
  { id: 'loss', x: 604, y: 365 },
]

// Box labels that must fit the node width. The details panel uses the full names.
const SHORT: Partial<Record<ComponentId, string>> = {
  attn_proj: 'Projections',
  rope: 'Rotary',
  out_proj: 'Out projection',
}

const WIRES = [
  'M138 168 H152 V83 H166',
  'M298 83 H312',
  'M444 83 H458',
  'M590 83 H604',
  'M152 168 V253 H312',
  'M444 253 H458',
  'M152 168 H758',
  'M736 83 H758 V168',
  'M590 253 H758 V168',
  'M758 168 V330 H152 V408 H166',
  'M298 408 H385',
  'M517 408 H604',
]

export function Anatomy({ config, profile, ranks, selected, select }: ViewProps) {
  const list = COMPONENTS.map((c) => ({ id: c.id, ...profile.components[c.id], ...ranks[c.id] }))
  const max = Math.max(...list.flatMap((c) => [c.c2, c.c3_med]))
  const topEnergy = list.reduce((a, b) => (b.c3_med > a.c3_med ? b : a))
  const topWaste = list.reduce((a, b) => (b.c4_med > a.c4_med ? b : a))
  const stats = [
    ['Parameters', `${(config.params / 1e9).toFixed(2)} B`],
    ['Memory-bound', `${list.filter((c) => c.memory_bound).length} of ${list.length}`],
    ['Most energy', `${nameOf(topEnergy.id)} ${pct(topEnergy.c3_med)}`],
    ['Largest waste', `${nameOf(topWaste.id)} ${points(topWaste.c4_med)}`],
    ['Unattributed energy', pct(profile.unattributed.c3_med)],
  ]

  return (
    <>
      <dl className="stats">
        {stats.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <p className="swipe muted">Swipe sideways to see the whole model, or pick a component from the numbered list.</p>
      <div className="canvas" tabIndex={0} role="region" aria-label="Model data flow">
        <div className="diagram">
          <svg viewBox="0 0 776 470" aria-hidden="true">
            <rect className="block" x="144" y="8" width="626" height="305" rx="14" />
            {WIRES.map((d) => (
              <g key={d}>
                <path className="wire" d={d} />
                <path className="flow" d={d} />
              </g>
            ))}
            <circle className="sum" cx="758" cy="168" r="11" />
            <path className="wire" d="M752 168 h12 M758 162 v12" />
          </svg>
          <p className="label" style={{ left: 160, top: 134 }}>
            Residual stream
          </p>
          <p className="label" style={{ left: 160, top: 276 }}>
            Decoder block × {config.layers}
          </p>
          <p className="label" style={{ left: 6, top: 94 }}>
            {config.tokens.toLocaleString('en')} tokens in
          </p>
          {NODES.map(({ id, x, y }, k) => {
            const c = profile.components[id]
            return (
              <button
                key={k}
                type="button"
                className={c.memory_bound ? 'node memory' : 'node'}
                style={{ left: x, top: y, width: W, height: H }}
                aria-pressed={selected === id}
                aria-label={`${nameOf(id)}: energy ${pct(c.c3_med)}, compute ${pct(c.c2)}, ${c.memory_bound ? 'memory' : 'compute'}-bound`}
                onClick={() => select(id)}
              >
                <span className="name">{SHORT[id] ?? nameOf(id)}</span>
                {([['energy', c.c3_med], ['compute', c.c2]] as const).map(([kind, v]) => (
                  <span key={kind} className="bar">
                    <i className={kind} style={{ width: `${(v / max) * 100}%` }} />
                    <b>{pct(v)}</b>
                  </span>
                ))}
              </button>
            )
          })}
        </div>
      </div>
      <ul className="legend">
        <li>
          <i className="energy" /> Energy share (upper bar)
        </li>
        <li>
          <i className="compute" /> Compute share (lower bar)
        </li>
        <li>
          <i className="dashed" /> Dashed border: memory-bound
        </li>
      </ul>
      <ol className="timeline">
        {COMPONENTS.map((c, k) => (
          <li key={c.id}>
            <button type="button" aria-pressed={selected === c.id} onClick={() => select(c.id)}>
              <span>{k + 1}</span>
              {c.name}
            </button>
          </li>
        ))}
      </ol>
    </>
  )
}
