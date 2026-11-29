import { useState } from 'react'
import { nameOf, type ComponentId } from '../components/info'
import type { Config, Profile } from '../data/types'
import { OpenUp } from '../explain/OpenUp'
import type { Outcome } from '../sandbox/change'
import { shares } from '../views/shares'
import { Flow } from './Flow'
import { Guide } from './Guide'

interface Props {
  config: Config
  profile: Profile
  ridge: (id: ComponentId) => number
  outcome: Outcome
  changed?: ComponentId
  selected: ComponentId
  select: (id: ComponentId) => void
  tryChange: (id: ComponentId) => void
}

export function Stage({ config, profile, ridge, outcome, changed, selected, select, tryChange }: Props) {
  const [zoom, setZoom] = useState(false)
  const [op, setOp] = useState(0)
  const s = shares(profile)
  const pick = (id: ComponentId) => {
    setOp(0)
    select(id)
  }
  const open = (z: boolean) => {
    setOp(0)
    setZoom(z)
  }

  return (
    <div className="stage">
      <nav className="crumbs" aria-label="Zoom level">
        <button type="button" className={zoom ? 'link' : 'here'} onClick={() => open(false)} disabled={!zoom}>
          Whole model
        </button>
        {zoom ? (
          <>
            <span aria-hidden="true">/</span>
            <span className="here">{nameOf(selected)}</span>
          </>
        ) : (
          <span className="note">Click a card to read about it. Click it again to open it up.</span>
        )}
      </nav>
      <div className="lens" key={zoom ? `in/${selected}` : 'out'}>
        {zoom ? (
          <OpenUp id={selected} config={config} at={op} setAt={setOp} />
        ) : (
          <Flow
            layers={config.layers}
            energy={outcome.energy}
            base={s.energy}
            compute={s.compute}
            memory={s.memory}
            showCompute={!outcome.swap}
            changed={changed}
            selected={selected}
            select={pick}
            open={() => open(true)}
          />
        )}
      </div>
      <ul className="legend">
        <li>
          <i className="energy" /> Energy share
        </li>
        <li>
          <i className="compute" /> Compute share
        </li>
        <li>
          <i className="dashed" /> Dashed card: memory-bound
        </li>
        <li>
          <i className="was-key" /> Outline: before the change
        </li>
      </ul>
      <Guide
        config={config}
        profile={profile}
        ridge={ridge}
        selected={selected}
        select={pick}
        zoom={zoom}
        setZoom={open}
        op={op}
        setOp={setOp}
        tryChange={() => tryChange(selected)}
      />
    </div>
  )
}
