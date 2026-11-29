import { num } from '../components/format'
import { COMPONENTS } from '../components/info'
import { Eq, Fold } from '../learn/Fold'
import type { ViewProps } from './types'

const LO = -2
const HI = 3
const at = (v: number) => `${((Math.log10(v) - LO) / (HI - LO)) * 100}%`

export function Roofline({ data, config, profile, selected, select }: ViewProps) {
  return (
    <>
      <p className="lede">
        A GPU can be slowed by arithmetic or by memory. The roofline model says which, from one number per part: how many
        operations it does for every byte it moves.
      </p>
      <Fold title="The roofline model">
        <Eq>arithmetic intensity C1 = FLOPs / bytes moved</Eq>
        <Eq>ridge = peak FLOP/s / peak bytes/s</Eq>
        <p>
          A part left of the ridge cannot be fed fast enough: memory sets its speed and the arithmetic units wait. A part
          right of it is limited by arithmetic. Predicted time is t̂ = max(FLOPs / peak, bytes / bandwidth).
        </p>
      </Fold>
      <Fold title="The T4 numbers used">
        <p>
          FP32: 8.1 TFLOP/s on CUDA cores. FP16: 65 TFLOP/s on tensor cores for matrix products, and 16.2 TFLOP/s on CUDA
          cores for everything else (an assumption: twice FP32; no NVIDIA document states it). Bandwidth: 320 GB/s. That
          puts the ridge at 25.3 FLOP/B in FP32, 203 FLOP/B for FP16 matrix products, and 50.6 FLOP/B for FP16 elementwise
          work.
        </p>
        <p>
          Parts that mix matrix products and elementwise work use a FLOP-weighted harmonic peak, so their ridge lies
          between the two. Bytes assume no cache reuse between operators, which matches the rotating input buffers of the
          measurement. If FP16 elementwise ran at 8.1 TFLOP/s, or bandwidth were 300 GB/s, no tested part would change
          class.
        </p>
      </Fold>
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
