import { useEffect } from 'react'
import type { ViewProps } from '../views/types'
import { num, pct, points } from './format'
import { COMPONENTS } from './info'

/** Right panel: the selected component, stepped through in data-flow order. */
export function Inspector({ data, config, profile, ranks, selected, select }: ViewProps) {
  const i = COMPONENTS.findIndex((c) => c.id === selected)
  const info = COMPONENTS[i]
  const p = profile.components[selected]
  const r = ranks[selected]
  const rule = data.ranking.decision_rule.find((d) => d.component === selected)
  const evidence = data.ranking.capability.find((c) => c.component === selected)
  const prev = COMPONENTS[i - 1]
  const next = COMPONENTS[i + 1]

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Arrow keys keep their usual job on form controls and scrollable regions.
      if ((e.target as Element).closest?.('input, .canvas, .scroll, .timeline')) return
      if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return
      if (e.key === 'ArrowRight' && next) select(next.id)
      if (e.key === 'ArrowLeft' && prev) select(prev.id)
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  })

  return (
    <aside className="card inspector" id="details" aria-label="Component details">
      <p className="muted">
        Component {i + 1} of {COMPONENTS.length}
      </p>
      <h2 aria-live="polite">{info.name}</h2>
      <p className={p.memory_bound ? 'tag memory' : 'tag'}>{p.memory_bound ? 'Memory-bound' : 'Compute-bound'}</p>
      <p>{info.what}</p>
      <p className="note">{info.idea}</p>
      <dl>
        <dt>Energy share</dt>
        <dd>
          {pct(p.c3_med)} <span className="muted">IQR {pct(p.c3_iqr)}</span>
        </dd>
        <dt>Compute share</dt>
        <dd>{pct(p.c2)}</dd>
        <dt>Waste score</dt>
        <dd>
          <strong>{points(r.c4_med)}</strong> <span className="muted">rank {r.rank_c4} of 8</span>
        </dd>
        <dt>Arithmetic intensity</dt>
        <dd>
          {num(p.c1)} FLOP/B <span className="muted">ridge {num(data.ridge[`${config.id}/${selected}`])}</span>
        </dd>
      </dl>
      <p className="note verdict">
        {rule
          ? `Hypothesis ${rule.verdict}: waste was positive and above its IQR in ${rule.both} of ${rule.memory_bound} memory-bound configurations.`
          : 'Reported only. The decision rule does not test this component.'}
      </p>
      {evidence && (
        <details>
          <summary>Published ablation evidence</summary>
          <p>{evidence.evidence}</p>
          <p className="muted">{evidence.citation}</p>
          <p className="muted">{evidence.note}</p>
        </details>
      )}
      <div className="steps">
        <button type="button" disabled={!prev} onClick={() => prev && select(prev.id)}>
          Back
        </button>
        <button type="button" className="primary" disabled={!next} onClick={() => next && select(next.id)}>
          {next ? `Next: ${next.name}` : 'Last component'}
        </button>
        <p className="hint">Left and right arrow keys also step through components.</p>
      </div>
    </aside>
  )
}
