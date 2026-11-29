import { useEffect, useState } from 'react'
import { COMPONENTS, type ComponentId } from '../components/info'
import type { Config, Profile } from '../data/types'
import { verdict } from './verdict'

interface Props {
  config: Config
  profile: Profile
  ridge: (id: ComponentId) => number
  selected: ComponentId
  select: (id: ComponentId) => void
  change: () => void
}

/** The explainer: a guided pass through the model, and a reading of whichever part is selected. */
export function Tour({ config, profile, ridge, selected, select, change }: Props) {
  const [playing, setPlaying] = useState(false)
  const i = COMPONENTS.findIndex((c) => c.id === selected)
  const info = COMPONENTS[i]
  const v = verdict(profile.components[selected], ridge(selected))

  useEffect(() => {
    if (!playing) return
    const t = setTimeout(
      () => (i < COMPONENTS.length - 1 ? select(COMPONENTS[i + 1].id) : setPlaying(false)),
      7000,
    )
    return () => clearTimeout(t)
  }, [playing, i, select])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Arrow keys keep their usual job on form controls and scrollable regions.
      if ((e.target as Element).closest?.('input, .scene-scroll, .scroll')) return
      if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return
      const k = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : i
      if (k !== i && COMPONENTS[k]) {
        setPlaying(false)
        select(COMPONENTS[k].id)
      }
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  })

  const go = (k: number) => {
    setPlaying(false)
    select(COMPONENTS[k].id)
  }

  return (
    <section className="tour" aria-label="Guided walk-through">
      <div className="tour-controls">
        <button
          type="button"
          className="play"
          onClick={() => {
            if (!playing) select(COMPONENTS[0].id)
            setPlaying(!playing)
          }}
        >
          {playing ? 'Pause' : 'Walk me through a pass'}
        </button>
        <button type="button" onClick={() => go(i - 1)} disabled={i === 0} aria-label="Previous step">
          ←
        </button>
        <span>
          Stop {i + 1} of {COMPONENTS.length}
        </span>
        <button type="button" onClick={() => go(i + 1)} disabled={i === COMPONENTS.length - 1} aria-label="Next step">
          →
        </button>
      </div>
      <div className="tour-text" aria-live="polite">
        <h2>{info.name}</h2>
        <p>
          {info.what} <span className="muted">In {config.id}:</span>
        </p>
        <p className={v.wasteful ? 'call yes' : 'call'}>{v.headline}</p>
        <p>{v.text}</p>
        <p>{v.roofline}</p>
        <button type="button" className="link" onClick={change}>
          Try changing it in the sandbox
        </button>
      </div>
    </section>
  )
}
