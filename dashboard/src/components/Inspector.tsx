import { useEffect, useState } from 'react'
import type { ViewProps } from '../views/types'
import { num, pct, points } from './format'
import { COMPONENTS } from './info'

const TABS = ['Numbers', 'Why', 'Evidence'] as const

/** The folder beside the model: one component, three tabs. */
export function Inspector({ data, config, profile, ranks, selected, select, show }: ViewProps) {
  const [tab, setTab] = useState<(typeof TABS)[number]>('Numbers')
  const i = COMPONENTS.findIndex((c) => c.id === selected)
  const info = COMPONENTS[i]
  const p = profile.components[selected]
  const r = ranks[selected]
  const rule = data.ranking.decision_rule.find((d) => d.component === selected)
  const evidence = data.ranking.capability.find((c) => c.component === selected)
  const prev = COMPONENTS[(i + COMPONENTS.length - 1) % COMPONENTS.length]
  const next = COMPONENTS[(i + 1) % COMPONENTS.length]

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Arrow keys keep their usual job on form controls and scrollable regions.
      if ((e.target as Element).closest?.('input, .scene-scroll, .scroll')) return
      if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return
      if (e.key === 'ArrowRight') select(next.id)
      if (e.key === 'ArrowLeft') select(prev.id)
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  })

  return (
    <aside className="folder inspector" id="details" aria-label="Component details">
      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      <div className="leaf" role="tabpanel">
        <div className="pager">
          <button type="button" onClick={() => select(prev.id)} aria-label={`Previous component: ${prev.name}`}>
            ←
          </button>
          <h2 aria-live="polite">{info.name}</h2>
          <button type="button" onClick={() => select(next.id)} aria-label={`Next component: ${next.name}`}>
            →
          </button>
        </div>
        {tab === 'Numbers' && (
          <>
            <p className="big">{points(r.c4_med)}</p>
            <p className="muted">
              waste score, rank {r.rank_c4} of 8, {p.memory_bound ? 'memory' : 'compute'}-bound
            </p>
            <dl>
              <dt>Energy share</dt>
              <dd>{pct(p.c3_med)}</dd>
              <dt>Spread of energy share (IQR)</dt>
              <dd>{pct(p.c3_iqr)}</dd>
              <dt>Compute share</dt>
              <dd>{pct(p.c2)}</dd>
              <dt>FLOP per byte</dt>
              <dd>{num(p.c1)}</dd>
              <dt>Ridge point</dt>
              <dd>{num(data.ridge[`${config.id}/${selected}`])}</dd>
            </dl>
          </>
        )}
        {tab === 'Why' && (
          <>
            <p>{info.what}</p>
            <p className="hand">{info.idea}</p>
            <p>
              {rule
                ? `Hypothesis ${rule.verdict}: waste was positive and above its IQR in ${rule.both} of ${rule.memory_bound} memory-bound configurations.`
                : 'Reported only. The decision rule does not test this component.'}
            </p>
          </>
        )}
        {tab === 'Evidence' &&
          (evidence ? (
            <>
              <p>{evidence.evidence}</p>
              <p className="muted">{evidence.citation}</p>
              <p className="muted">{evidence.note}</p>
            </>
          ) : (
            <p>The export holds no published ablation evidence for this component.</p>
          ))}
        <button type="button" className="cta" onClick={() => show(config.id, selected, 'sandbox')}>
          Try changes in the sandbox
        </button>
      </div>
    </aside>
  )
}
