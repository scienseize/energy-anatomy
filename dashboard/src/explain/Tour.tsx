import { useEffect, useState } from 'react'
import { COMPONENTS, type ComponentId } from '../components/info'
import type { Config, Profile } from '../data/types'
import { operations, short, size } from './ops'
import { verdict } from './verdict'

interface Props {
  config: Config
  profile: Profile
  ridge: (id: ComponentId) => number
  selected: ComponentId
  select: (id: ComponentId) => void
  zoom: boolean
  setZoom: (z: boolean) => void
  op: number
  setOp: (i: number) => void
  change: () => void
}

/** The narration beside the stage. On the model it steps through components; opened up, through operations. */
export function Tour({ config, profile, ridge, selected, select, zoom, setZoom, op, setOp, change }: Props) {
  const [playing, setPlaying] = useState(false)
  const i = COMPONENTS.findIndex((c) => c.id === selected)
  const info = COMPONENTS[i]
  const v = verdict(profile.components[selected], ridge(selected))
  const ops = operations(selected, config)
  const count = zoom ? ops.length : COMPONENTS.length
  const at = zoom ? op : i
  const step = (k: number) => (zoom ? setOp(k) : select(COMPONENTS[k].id))

  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => (at < count - 1 ? step(at + 1) : setPlaying(false)), zoom ? 2600 : 6500)
    return () => clearTimeout(t)
  })

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Arrow keys keep their usual job on form controls and scrollable regions.
      if ((e.target as Element).closest?.('input, .scene-scroll, .scroll')) return
      if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return
      if (e.key === 'Escape' && zoom) setZoom(false)
      const k = e.key === 'ArrowRight' ? at + 1 : e.key === 'ArrowLeft' ? at - 1 : at
      if (k !== at && k >= 0 && k < count) {
        setPlaying(false)
        step(k)
      }
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  })

  const go = (k: number) => {
    setPlaying(false)
    step(k)
  }
  const o = ops[Math.min(op, ops.length - 1)]

  return (
    <aside className="narrative" aria-label="Walk-through">
      <div className="tour-controls">
        <button
          type="button"
          className="play"
          onClick={() => {
            if (!playing && at === count - 1) step(0)
            setPlaying(!playing)
          }}
        >
          {playing ? 'Pause' : zoom ? 'Run the operations' : 'Walk me through a pass'}
        </button>
        <button type="button" onClick={() => go(at - 1)} disabled={at === 0} aria-label="Previous step">
          ←
        </button>
        <span>
          {zoom ? 'Operation' : 'Stop'} {at + 1} of {count}
        </span>
        <button type="button" onClick={() => go(at + 1)} disabled={at === count - 1} aria-label="Next step">
          →
        </button>
      </div>
      <div className="progress" aria-hidden="true">
        <i style={{ width: `${((at + 1) / count) * 100}%` }} />
      </div>
      <div className="tour-text" aria-live="polite" key={zoom ? `${selected}/${op}` : selected}>
        {zoom ? (
          <>
            <p className="muted">Inside {info.name.toLowerCase()}</p>
            <h2>{o.name}</h2>
            <p>{o.note}</p>
            <p className="shape">
              {o.shape.map((n) => n.toLocaleString('en')).join(' × ')}
              <span>{o.axes}</span>
              <span>{short(size(o.shape))} values</span>
            </p>
            <p className="muted">
              Forward pass shown. The measurement covers forward and backward, so every tensor here is also read again on
              the way back.
            </p>
            <button type="button" className="link" onClick={() => setZoom(false)}>
              Back to the whole model
            </button>
          </>
        ) : (
          <>
            <h2>{info.name}</h2>
            <p>{info.what}</p>
            <p className={v.wasteful ? 'call yes' : 'call'}>{v.headline}</p>
            <p>{v.text}</p>
            <p>{v.roofline}</p>
            <div className="links">
              <button type="button" className="link" onClick={() => setZoom(true)}>
                Open it up
              </button>
              <button type="button" className="link" onClick={change}>
                Change it in the sandbox
              </button>
            </div>
          </>
        )}
      </div>
    </aside>
  )
}
