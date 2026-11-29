import { ComponentTable } from '../components/ComponentTable'
import { pct, points } from '../components/format'
import { COMPONENTS, nameOf } from '../components/info'
import { OpenUp } from '../explain/OpenUp'
import { Tour } from '../explain/Tour'
import { Scene } from '../scene/Scene'
import { shares } from './shares'
import type { ViewProps } from './types'

export function Anatomy({ data, config, profile, selected, select, show }: ViewProps) {
  const s = shares(profile)
  const ids = COMPONENTS.map((c) => c.id)
  const wasteful = ids.reduce((a, b) => (s.energy[b] - s.compute[b] > s.energy[a] - s.compute[a] ? b : a))
  return (
    <>
      <p className="reading">
        One training pass through the model, with its {config.layers} decoder blocks folded into one. Select any part to
        study it. <strong>{nameOf(wasteful)}</strong> wastes the most here (
        {points(s.energy[wasteful] - s.compute[wasteful])}).
      </p>
      <Scene {...s} selected={selected} select={select} />
      <Tour
        config={config}
        profile={profile}
        ridge={(id) => data.ridge[`${config.id}/${id}`]}
        selected={selected}
        select={select}
        change={() => show(config.id, selected, 'sandbox')}
      />
      <OpenUp key={`${config.id}/${selected}`} id={selected} config={config} />
      <h2>All components</h2>
      <p className="muted">Energy outside the eight components: {pct(profile.unattributed.c3_med)}.</p>
      <ComponentTable profile={profile} selected={selected} select={select} />
    </>
  )
}
