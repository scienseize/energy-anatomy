import { points } from '../components/format'
import { COMPONENTS, nameOf } from '../components/info'
import { Fold } from '../learn/Fold'
import { FINDINGS } from './headlines'
import type { ViewProps } from './types'

export function Findings({ data, config, ranks, selected, select, show }: ViewProps) {
  const max = Math.max(...Object.values(ranks).map((r) => Math.abs(r.c4_med)))
  return (
    <>
      <ol className="findings">
        {FINDINGS.map((f) => (
          <li key={f.title}>
            <h3>{f.title}</h3>
            <p>{f.body}</p>
            <Fold title="More detail">
              <p>{f.detail}</p>
            </Fold>
            <button type="button" className="link" onClick={() => show(f.config, f.component, f.view)}>
              {f.view === 'sandbox' ? 'Try the change' : 'See it on the model'}
            </button>
          </li>
        ))}
      </ol>
      <p className="muted">Summarized from Chapter IV of the manuscript. The results hold for the tested T4 benchmark.</p>

      <h3>Decision rule</h3>
      <p>
        A memory-bound component supports the hypothesis when its waste score is positive in most configurations where it
        is memory-bound, and its median is larger than its interquartile range across passes. The input lookup depends on
        how the unattributed energy is allocated.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Component</th>
              <th>Memory-bound configurations</th>
              <th>Positive waste</th>
              <th>Above IQR</th>
              <th>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {data.ranking.decision_rule.map((d) => (
              <tr key={d.component}>
                <th scope="row">{nameOf(d.component)}</th>
                <td>
                  {d.memory_bound} of {d.configs}
                </td>
                <td>{d.c4_pos}</td>
                <td>{d.c4_above_iqr}</td>
                <td>{d.verdict}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Waste scores in {config.id}</h3>
      <div className="strip waste">
        {[...COMPONENTS]
          .sort((a, b) => ranks[b.id].c4_med - ranks[a.id].c4_med)
          .map((c) => {
            const v = ranks[c.id].c4_med
            const width = `${(Math.abs(v) / max) * 50}%`
            return (
              <button key={c.id} type="button" className="row" aria-pressed={selected === c.id} onClick={() => select(c.id)}>
                <span>{c.name}</span>
                <span className="track">
                  <i className="zero" />
                  <i className={v >= 0 ? 'diverge energy' : 'diverge compute'} style={v >= 0 ? { left: '50%', width } : { right: '50%', width }} />
                </span>
                <span className="value">{points(v)}</span>
              </button>
            )
          })}
      </div>
      <p className="muted">Right of zero: more energy than compute. Left of zero: less energy than compute.</p>
    </>
  )
}
