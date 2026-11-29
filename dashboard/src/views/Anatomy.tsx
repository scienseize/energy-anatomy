import { useState } from 'react'
import { ComponentTable } from '../components/ComponentTable'
import { pct } from '../components/format'
import { nameOf } from '../components/info'
import { OpenUp } from '../explain/OpenUp'
import { Tour } from '../explain/Tour'
import { Scene } from '../scene/Scene'
import { shares } from './shares'
import type { ViewProps } from './types'

export function Anatomy({ data, config, profile, selected, select, show }: ViewProps) {
  const [zoom, setZoom] = useState(false)
  const [op, setOp] = useState(0)
  const s = shares(profile)
  const pick = (id: typeof selected) => {
    setOp(0)
    select(id)
  }
  const open = (z: boolean) => {
    setOp(0)
    setZoom(z)
  }

  return (
    <>
      <div className="explainer">
        <div className="stage">
          <nav className="crumbs" aria-label="Zoom level">
            <button type="button" className={zoom ? 'link' : 'here'} onClick={() => open(false)} disabled={!zoom}>
              Whole model, {config.layers} blocks folded into one
            </button>
            {zoom && (
              <>
                <span aria-hidden="true">/</span>
                <span className="here">{nameOf(selected)}</span>
              </>
            )}
          </nav>
          <div className="lens" key={zoom ? `in/${selected}` : 'out'}>
            {zoom ? (
              <OpenUp id={selected} config={config} at={op} setAt={setOp} />
            ) : (
              <Scene {...s} selected={selected} select={pick} open={() => open(true)} />
            )}
          </div>
        </div>
        <Tour
          config={config}
          profile={profile}
          ridge={(id) => data.ridge[`${config.id}/${id}`]}
          selected={selected}
          select={pick}
          zoom={zoom}
          setZoom={open}
          op={op}
          setOp={setOp}
          change={() => show(config.id, selected, 'sandbox')}
        />
      </div>
      <h2>All components</h2>
      <p className="muted">Energy outside the eight components: {pct(profile.unattributed.c3_med)}.</p>
      <ComponentTable profile={profile} selected={selected} select={pick} />
    </>
  )
}
