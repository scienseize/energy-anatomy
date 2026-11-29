import { useState } from 'react'
import { ComponentTable } from '../components/ComponentTable'
import { points } from '../components/format'
import { COMPONENTS, nameOf, type ComponentId } from '../components/info'
import { Scene } from '../scene/Scene'
import { swap, whatIf } from '../sandbox/math'
import { caution, SWAPS } from '../sandbox/swaps'
import { shares } from './shares'
import type { ViewProps } from './types'

const signed = (saving: number) => `${saving >= 0 ? '−' : '+'}${Math.abs(saving).toFixed(2)}%`

export function Sandbox({ data, config, profile, selected, select }: ViewProps) {
  const [mode, setMode] = useState<'measured' | 'whatif'>('measured')
  const [picked, setPicked] = useState<string>()
  const [cut, setCut] = useState(30)
  const s = shares(profile)
  const options = data.sandbox.swaps.filter((x) => x.config === config.id && x.replaces.includes(selected))
  const choice = options.find((x) => x.substitution === picked) ?? options[0]

  let energy = s.energy
  let saving = 0
  if (mode === 'measured' && choice) {
    const replaced = choice.replaces as ComponentId[]
    energy = swap(s.energy, replaced, replaced[replaced.length - 1], choice.delta_pct_med, choice.sub_c3_med)
    saving = choice.delta_pct_med
  } else if (mode === 'whatif') {
    const r = whatIf(s.energy, selected, cut / 100)
    energy = r.shares
    saving = r.saving * 100
  }

  const info = choice && SWAPS[choice.substitution]
  const proof = choice && data.sandbox.substitutions[choice.substitution]
  const warn = choice && caution(choice.substitution, config.precision)
  // The cut in this component alone that would save as much as the measured swap does.
  const match =
    choice && choice.replaces.length === 1 ? choice.delta_pct_med / 100 / s.energy[selected] : undefined

  return (
    <>
      <div className="pick">
        <label>
          Component to change
          <select value={selected} onChange={(e) => select(e.target.value as ComponentId)}>
            {COMPONENTS.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}, {points(s.energy[c.id] - s.compute[c.id])}
              </option>
            ))}
          </select>
        </label>
        <div className="mode" role="group" aria-label="Kind of change">
          <button type="button" aria-pressed={mode === 'measured'} onClick={() => setMode('measured')}>
            Measured swaps
          </button>
          <button type="button" aria-pressed={mode === 'whatif'} onClick={() => setMode('whatif')}>
            What if
          </button>
        </div>
      </div>

      {mode === 'measured' ? (
        <div className="options">
          {options.length === 0 && (
            <p>
              No substitution was measured for {nameOf(selected).toLowerCase()}. Use “What if” to explore it.
            </p>
          )}
          {options.map((o) => (
            <button
              key={o.substitution}
              type="button"
              className="option"
              aria-pressed={o === choice}
              onClick={() => setPicked(o.substitution)}
            >
              <strong>{SWAPS[o.substitution]?.name ?? o.substitution}</strong>
              <span>{SWAPS[o.substitution]?.kind}</span>
              {o.substitution === 'linear_core' && config.precision === 'fp16' && (
                <span className="bad">Correctness unverified</span>
              )}
              <b className={o.delta_pct_med >= 0 ? 'good' : 'bad'}>{signed(o.delta_pct_med)} energy</b>
            </button>
          ))}
        </div>
      ) : (
        <div className="whatif">
          <p className="warn">Hypothetical. Nobody measured this. Compute shares are held at their baseline values.</p>
          <label>
            If {nameOf(selected).toLowerCase()} used <strong>{cut}% less</strong> energy
            <input type="range" min="0" max="100" value={cut} onChange={(e) => setCut(Number(e.target.value))} />
          </label>
          {match !== undefined && match > 0 && match <= 1 && (
            <button type="button" className="link" onClick={() => setCut(Math.round(match * 100))}>
              Match the {info?.name.toLowerCase()} saving ({Math.round(match * 100)}%)
            </button>
          )}
        </div>
      )}

      <div className="outcome" aria-live="polite">
        <p className="big">{signed(saving)}</p>
        <p>
          {mode === 'measured' && choice
            ? `Estimated change in model forward-and-backward GPU energy, ${choice.n_passes} passes, IQR ${choice.delta_pct_iqr.toFixed(2)} points. Pass energy ${choice.e_total_base_j.toFixed(0)} J to ${choice.e_total_sub_j.toFixed(0)} J.`
            : mode === 'whatif'
              ? `Hypothetical change in pass energy. New waste score for ${nameOf(selected).toLowerCase()}: ${points(energy[selected] - s.compute[selected])}.`
              : 'Nothing is swapped.'}
        </p>
      </div>
      {warn && mode === 'measured' && <p className="warn">{warn}</p>}

      <Scene
        {...s}
        energy={energy}
        ghost={s.energy}
        energyOnly={mode === 'measured' && Boolean(choice)}
        selected={selected}
        select={select}
      />

      {mode === 'measured' && choice && proof && (
        <section className="proof">
          <h2>Before you adopt it</h2>
          <p>{proof.mechanism.replace(/^./, (c) => c.toUpperCase())}.</p>
          <p>
            {proof.published_value
              ? `Published result (${proof.published_metric}): ${proof.published_value}.`
              : 'No published efficiency result is used for this technique.'}
          </p>
          <p className="muted">{proof.source}</p>
          <p className="muted">
            Training quality was not evaluated. Each swap was estimated on its own; combined swaps are outside the study.
          </p>
        </section>
      )}

      {mode === 'whatif' || !choice ? (
        <ComponentTable profile={profile} selected={selected} select={select} energy={energy} />
      ) : (
        <p className="muted">
          A swap also changes the compute shares, which the study does not report for swapped models. So the sandbox
          shows energy alone, and no new waste score, for a measured swap.
        </p>
      )}
    </>
  )
}
