import { points } from '../components/format'
import { COMPONENTS, nameOf, type ComponentId } from '../components/info'
import type { Config, Dataset } from '../data/types'
import { swapsFor, type Change, type Outcome } from '../sandbox/change'
import { caution, SWAPS } from '../sandbox/swaps'

const FIELDS = [
  { key: 'model', label: 'Model' },
  { key: 'seq_len', label: 'Tokens per sequence' },
  { key: 'precision', label: 'Precision' },
] as const

const text = (v: string) => v.replace('pythia-', 'Pythia ').replace(/m$|b$/, (u) => u.toUpperCase()).replace('fp', 'FP')
const signed = (x: number) => `${x >= 0 ? '−' : '+'}${Math.abs(x).toFixed(2)}%`

interface Props {
  data: Dataset
  config: Config
  setConfig: (c: Config) => void
  change: Change
  setChange: (c: Change) => void
  outcome: Outcome
  base: Record<ComponentId, number>
  compute: Record<ComponentId, number>
}

/** Pick a configuration and a change, like the input bar of an explainer. */
export function TopBar({ data, config, setConfig, change, setChange, outcome, base, compute }: Props) {
  const options = swapsFor(data, config, change.id)
  const value = change.kind === 'swap' ? `swap:${change.sub}` : change.kind
  const s = outcome.swap
  const proof = s && data.sandbox.substitutions[s.substitution]
  const warn = s && caution(s.substitution, config.precision)
  const name = nameOf(change.id).toLowerCase()

  return (
    <div className="topbar" id="try">
      <div className="controls">
        {FIELDS.map(({ key, label }) => (
          <label key={key}>
            {label}
            <select
              value={String(config[key])}
              onChange={(e) => {
                const match = data.configs.find((c) =>
                  FIELDS.every((f) => String(c[f.key]) === (f.key === key ? e.target.value : String(config[f.key]))),
                )
                if (match) setConfig(match)
              }}
            >
              {[...new Set(data.configs.map((c) => String(c[key])))].map((v) => (
                <option key={v} value={v}>
                  {text(v)}
                </option>
              ))}
            </select>
          </label>
        ))}
        <span className="divider" aria-hidden="true" />
        <label>
          Change
          <select
            id="change-part"
            value={change.id}
            onChange={(e) => setChange({ ...change, id: e.target.value as ComponentId, kind: 'none' })}
          >
            {COMPONENTS.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({points(base[c.id] - compute[c.id])})
              </option>
            ))}
          </select>
        </label>
        <label>
          To
          <select
            value={value}
            onChange={(e) => {
              const v = e.target.value
              setChange(
                v.startsWith('swap:')
                  ? { ...change, kind: 'swap', sub: v.slice(5) }
                  : { ...change, kind: v as Change['kind'] },
              )
            }}
          >
            <option value="none">nothing, as measured</option>
            {options.length > 0 && (
              <optgroup label="Measured on the T4">
                {options.map((o) => (
                  <option key={o.substitution} value={`swap:${o.substitution}`}>
                    {SWAPS[o.substitution]?.name ?? o.substitution}
                  </option>
                ))}
              </optgroup>
            )}
            <optgroup label="Not measured">
              <option value="whatif">what if it used less energy</option>
            </optgroup>
          </select>
        </label>
        {change.kind === 'whatif' && (
          <label className="cut">
            {change.cut}% less
            <input
              type="range"
              min="0"
              max="100"
              value={change.cut}
              onChange={(e) => setChange({ ...change, cut: Number(e.target.value) })}
            />
          </label>
        )}
        {change.kind !== 'none' && (
          <button type="button" className="reset" onClick={() => setChange({ ...change, kind: 'none' })}>
            Reset
          </button>
        )}
      </div>
      <div className="result" aria-live="polite">
        {change.kind === 'none' ? (
          <p className="muted">Showing the measured model. Pick a part and a change to see what it would do.</p>
        ) : (
          <>
            <p className={outcome.saving >= 0 ? 'delta good' : 'delta bad'}>{signed(outcome.saving)}</p>
            <p>
              {s
                ? `${SWAPS[s.substitution]?.name} in place of the ${name}: estimated change in the energy of a training step, median of ${s.n_passes} measured passes. ${SWAPS[s.substitution]?.kind}.`
                : `If the ${name} used ${change.cut}% less energy, the training step would use ${Math.abs(outcome.saving).toFixed(2)}% less. Hypothetical: nobody measured this.`}{' '}
              {warn}
              {s && ' The diagram shows energy only, because the study reports no compute shares for swapped models.'}
            </p>
            {proof && (
              <details>
                <summary>Why it works, and the published evidence</summary>
                <p>{proof.mechanism.replace(/^./, (c) => c.toUpperCase())}.</p>
                {proof.published_value && (
                  <p>
                    {proof.published_metric}: {proof.published_value}.
                  </p>
                )}
                <p className="muted">{proof.source}</p>
                <p className="muted">Training quality was not evaluated. Each swap was estimated on its own.</p>
              </details>
            )}
          </>
        )}
      </div>
    </div>
  )
}
