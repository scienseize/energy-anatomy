import { useEffect, useState } from 'react'
import { COMPONENTS, type ComponentId } from '../components/info'
import type { Config, Profile } from '../data/types'
import { operations, short, size } from '../explain/ops'
import { verdict } from '../explain/verdict'

const INTRO = [
  {
    title: 'What you are looking at',
    body: 'One training step of a Pythia transformer, forward and backward, measured on an NVIDIA T4. Each row is one token’s vector moving through the model. Each outlined region is one measured component, labelled with its share of the GPU energy and its share of the arithmetic.',
  },
  {
    title: 'The waste score',
    body: 'Waste score = energy share minus compute share. A positive score means the part costs more energy than its arithmetic explains. That usually happens when it waits on memory. Red tint marks positive waste; dashed outlines are memory-bound.',
  },
  {
    title: 'Try a change',
    body: 'Use the bar above the model. Swap a part for an alternative that was measured on the same GPU, or ask what would happen if it used less energy. The model redraws with the result.',
  },
]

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
  tryChange: () => void
}

/** The narration under the stage: intro, then each part; opened up, each operation. */
export function Guide({ config, profile, ridge, selected, select, zoom, setZoom, op, setOp, tryChange }: Props) {
  const [intro, setIntro] = useState<number | null>(0)
  const [playing, setPlaying] = useState(false)
  const i = COMPONENTS.findIndex((c) => c.id === selected)
  const ops = operations(selected, config)
  // One numbering across the intro and the eight parts, or across the operations when opened up.
  const count = zoom ? ops.length : INTRO.length + COMPONENTS.length
  const at = zoom ? op : (intro ?? INTRO.length + i)

  const step = (k: number) => {
    if (zoom) return setOp(k)
    if (k < INTRO.length) return setIntro(k)
    setIntro(null)
    select(COMPONENTS[k - INTRO.length].id)
  }

  // Selecting a card on the model leaves the intro.
  const [seen, setSeen] = useState(selected)
  if (seen !== selected) {
    setSeen(selected)
    setIntro(null)
  }

  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => (at < count - 1 ? step(at + 1) : setPlaying(false)), zoom ? 2600 : 6500)
    return () => clearTimeout(t)
  })

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Arrow keys keep their usual job on form controls and scrollable regions.
      if ((e.target as Element).closest?.('input, select, .flow-scroll, .scroll')) return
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
  const info = COMPONENTS[i]
  const v = verdict(profile.components[selected], ridge(selected))
  const o = ops[Math.min(op, ops.length - 1)]

  return (
    <div className="guide">
      <div className="guide-nav">
        <button
          type="button"
          className="play"
          onClick={() => {
            if (!playing && at === count - 1) step(0)
            setPlaying(!playing)
          }}
        >
          {playing ? 'Pause' : zoom ? 'Run the operations' : 'Play the tour'}
        </button>
        <div className="stepper">
          <button type="button" onClick={() => go(at - 1)} disabled={at === 0} aria-label="Previous">
            ←
          </button>
          <span>
            {at + 1} / {count}
          </span>
          <button type="button" onClick={() => go(at + 1)} disabled={at === count - 1} aria-label="Next">
            →
          </button>
        </div>
        <div className="progress" aria-hidden="true">
          <i style={{ width: `${((at + 1) / count) * 100}%` }} />
        </div>
      </div>
      <div className="guide-text" aria-live="polite" key={`${zoom}/${at}/${selected}`}>
        {zoom ? (
          <>
            <h2>
              {o.name} <span className="muted">inside {info.name.toLowerCase()}</span>
            </h2>
            <p>{o.note}</p>
            <p className="shape">
              {o.shape.map((n) => n.toLocaleString('en')).join(' × ')} <span>({o.axes}, {short(size(o.shape))} values)</span>
            </p>
            <p className="muted">
              Forward pass shown. The measurement covers forward and backward, so these tensors are read again on the way
              back.
            </p>
            <button type="button" className="link" onClick={() => setZoom(false)}>
              Back to the whole model
            </button>
          </>
        ) : intro !== null ? (
          <>
            <h2>{INTRO[intro].title}</h2>
            <p>{INTRO[intro].body}</p>
          </>
        ) : (
          <>
            <h2>
              {info.name} <span className={v.wasteful ? 'call yes' : 'call'}>{v.headline.toLowerCase()}</span>
            </h2>
            <p>
              {info.what} {v.text}
            </p>
            <p>{v.roofline}</p>
            <div className="links">
              <button type="button" className="link" onClick={() => setZoom(true)}>
                Open it up
              </button>
              <button type="button" className="link" onClick={tryChange}>
                Try a change on it
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
