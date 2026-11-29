import { num } from '../components/format'
import { COMPONENTS } from '../components/info'
import type { ViewProps } from './types'

const LO = -2
const HI = 3
const at = (v: number) => `${((Math.log10(v) - LO) / (HI - LO)) * 100}%`

export function Roofline({ data, config, profile, selected, select }: ViewProps) {
  return (
    <>
      <div className="strip">
        {COMPONENTS.map((c) => {
          const p = profile.components[c.id]
          const ridge = data.ridge[`${config.id}/${c.id}`]
          return (
            <button
              key={c.id}
              type="button"
              className="row"
              aria-pressed={selected === c.id}
              aria-label={`${c.name}: ${num(p.c1)} FLOP per byte, ridge ${num(ridge)}, ${p.memory_bound ? 'memory' : 'compute'}-bound`}
              onClick={() => select(c.id)}
            >
              <span>{c.name}</span>
              <span className="track">
                <i className="ridge" style={{ left: at(ridge) }} />
                <i className={p.memory_bound ? 'dot memory' : 'dot'} style={{ left: at(p.c1) }} />
              </span>
              <span className="value">{num(p.c1)}</span>
            </button>
          )
        })}
        <div className="row axis" aria-hidden="true">
          <span />
          <span className="track">
            {Array.from({ length: HI - LO + 1 }, (_, k) => 10 ** (LO + k)).map((t) => (
              <b key={t} style={{ left: at(t) }}>
                {t}
              </b>
            ))}
          </span>
          <span />
        </div>
      </div>
      <p className="muted">
        Arithmetic intensity in FLOP per byte, log scale. The upright mark is the ridge point for that component in{' '}
        {config.id}. A dot left of its mark is memory-bound (hollow); right of it is compute-bound (filled).
      </p>
    </>
  )
}
