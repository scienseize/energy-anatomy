import { points } from '../components/format'
import { COMPONENTS, nameOf } from '../components/info'
import type { ViewProps } from './types'

export function Decision({ data, config, ranks, selected, select }: ViewProps) {
  const max = Math.max(...Object.values(ranks).map((r) => Math.abs(r.c4_med)))
  return (
    <>
      <p>
        A memory-bound component supports the hypothesis when its waste score is positive in most configurations where it
        is memory-bound, and its median is larger than its interquartile range across passes.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Component</th>
              <th>Memory-bound configurations</th>
              <th>Positive waste</th>
              <th>Above IQR</th>
              <th>Both</th>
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
                <td>{d.both}</td>
                <td>
                  <span className="tag memory">{d.verdict}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Waste score in {config.id}</h2>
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
