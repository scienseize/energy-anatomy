import type { ViewProps } from '../views/types'
import { pct, points } from './format'
import { COMPONENTS, type ComponentId } from './info'

/** The same numbers as the scene, as text. `energy` overrides the measured shares in the sandbox. */
export function ComponentTable({
  profile,
  selected,
  select,
  energy,
}: Pick<ViewProps, 'profile' | 'selected' | 'select'> & { energy?: Record<ComponentId, number> }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Component</th>
            {energy && <th>Energy, measured</th>}
            <th>{energy ? 'Energy, after' : 'Energy share'}</th>
            <th>Compute share</th>
            <th>{energy ? 'Waste, measured' : 'Waste score'}</th>
            {energy && <th>Waste, after</th>}
          </tr>
        </thead>
        <tbody>
          {COMPONENTS.map((c) => {
            const p = profile.components[c.id]
            return (
              <tr key={c.id} className={selected === c.id ? 'on' : undefined}>
                <th scope="row">
                  <button type="button" className="link" aria-pressed={selected === c.id} onClick={() => select(c.id)}>
                    {c.name}
                  </button>
                </th>
                {energy && <td>{pct(p.c3_med)}</td>}
                <td>{pct(energy?.[c.id] ?? p.c3_med)}</td>
                <td>{pct(p.c2)}</td>
                <td>{points(p.c3_med - p.c2)}</td>
                {energy && <td>{points(energy[c.id] - p.c2)}</td>}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
