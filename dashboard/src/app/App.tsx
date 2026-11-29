import { useEffect, useState } from 'react'
import { ComponentTable } from '../components/ComponentTable'
import { COMPONENTS, type ComponentId } from '../components/info'
import { load } from '../data/load'
import type { Config, Dataset } from '../data/types'
import { Stage } from '../flow/Stage'
import { TopBar } from '../flow/TopBar'
import { apply, type Change } from '../sandbox/change'
import { Findings } from '../views/Findings'
import { Methods } from '../views/Methods'
import { Roofline } from '../views/Roofline'
import { shares } from '../views/shares'
import { pickConfig, toSearch } from './config'

const SECTIONS = [
  { id: 'explore', title: 'Explore' },
  { id: 'waste', title: 'Waste score' },
  { id: 'findings', title: 'Findings' },
  { id: 'roofline', title: 'Roofline' },
  { id: 'components', title: 'All components' },
  { id: 'methods', title: 'Methods' },
]

export function App() {
  const [data, setData] = useState<Dataset>()
  const [error, setError] = useState<string>()
  const [search, setSearch] = useState(location.search)
  const [hash, setHash] = useState(location.hash)
  const [change, setChange] = useState<Change>({ kind: 'none', id: 'attn_core', sub: '', cut: 30 })

  useEffect(() => {
    load().then(setData, (e: Error) => setError(e.message))
    const sync = () => {
      setSearch(location.search)
      setHash(location.hash)
    }
    // Each section is its own page: a new page starts at the top.
    const turn = () => {
      sync()
      scrollTo(0, 0)
    }
    addEventListener('popstate', sync)
    addEventListener('hashchange', turn)
    return () => {
      removeEventListener('popstate', sync)
      removeEventListener('hashchange', turn)
    }
  }, [])

  const page = SECTIONS.find((s) => `#${s.id}` === hash)?.id ?? 'explore'
  useEffect(() => {
    document.title = `${SECTIONS.find((s) => s.id === page)!.title} · Energy anatomy`
  }, [page])

  if (error)
    return (
      <div className="status" role="alert">
        <p>Could not load the data. {error}</p>
        <button type="button" onClick={() => location.reload()}>
          Try again
        </button>
      </div>
    )
  if (!data)
    return (
      <p className="status" role="status">
        Loading data.
      </p>
    )

  const config = pickConfig(data.configs, search)
  const wanted = new URLSearchParams(search).get('c')
  const selected: ComponentId = COMPONENTS.find((c) => c.id === wanted)?.id ?? 'attn_core'
  const go = (c: Config, component: ComponentId) => {
    const next = toSearch(c, component)
    history.replaceState(null, '', next + location.hash)
    setSearch(next)
  }
  const select = (id: ComponentId) => go(config, id)
  const open = (to: string) => {
    if (location.hash !== `#${to}`) location.hash = to
  }
  const tryChange = (id: ComponentId) => {
    select(id)
    setChange({ ...change, id, kind: 'none' })
    open('explore')
    setTimeout(() => document.getElementById('change-part')?.focus(), 50)
  }
  const profile = data.profile.find((p) => p.config === config.id)!
  const s = shares(profile)
  // With nothing changed, the change picker follows the selected component.
  const current = change.kind === 'none' ? { ...change, id: selected } : change
  const outcome = apply(data, config, s.energy, current)
  const props = {
    data,
    config,
    profile,
    ranks: data.ranking.per_config.find((r) => r.config === config.id)!.components,
    selected,
    select,
    show: (configId: string, component: ComponentId, view: string) => {
      go(data.configs.find((c) => c.id === configId) ?? config, component)
      if (view === 'sandbox') tryChange(component)
      else open('explore')
    },
  }

  return (
    <div className="page">
      <a
        className="skip"
        href="#content"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('content')?.focus()
        }}
      >
        Skip to content
      </a>
      <nav className="rail" aria-label="Sections">
        <strong className="brand">
          Energy <em>anatomy</em>
        </strong>
        {SECTIONS.map((sec, i) => (
          <a key={sec.id} href={`#${sec.id}`} aria-current={sec.id === page ? 'page' : undefined}>
            <span aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
            {sec.title}
          </a>
        ))}
      </nav>
      <main id="content" tabIndex={-1}>
        {page === 'explore' && (
        <section id="explore">
          <header className="title">
            <h1>
              Where a transformer <em>wastes</em> energy
            </h1>
            <p>
              An interactive look at a thesis study: which parts of a Pythia transformer use more GPU energy than their
              arithmetic explains, and what changes could fix that.
            </p>
          </header>
          <TopBar
            data={data}
            config={config}
            setConfig={(c) => go(c, selected)}
            change={current}
            setChange={(c) => {
              setChange(c)
              if (c.id !== selected) select(c.id)
            }}
            outcome={outcome}
            base={s.energy}
            compute={s.compute}
          />
          <Stage
            config={config}
            profile={profile}
            ridge={(id) => data.ridge[`${config.id}/${id}`]}
            outcome={outcome}
            changed={current.kind === 'none' ? undefined : current.id}
            selected={selected}
            select={select}
            tryChange={tryChange}
          />
        </section>
        )}

        {page === 'waste' && (
        <section id="waste" className="article page-body">
          <h2>What is the waste score?</h2>
          <p>
            Every part of a transformer does some share of the model's arithmetic, counted in floating-point operations.
            Every part also uses some share of the GPU's energy. If energy followed arithmetic, the two shares would match.
          </p>
          <p className="formula">
            Waste score <span>=</span> energy share <span>−</span> compute share
          </p>
          <p>
            A positive score marks a part that costs more energy than its arithmetic explains. The roofline model
            predicts why: a part that does few operations per byte of memory it moves keeps the GPU waiting on memory. The
            study tested this on 18 configurations: three model sizes, three sequence lengths and two precisions, ten
            measured passes each.
          </p>
          <p>
            The score is a diagnosis, not a ranking of importance. A part with a high score may still be essential. That
            is why the sandbox puts the published quality evidence next to each change.
          </p>
        </section>
        )}

        {page === 'findings' && (
        <section id="findings" className="article page-body">
          <h2>What the study found</h2>
          <Findings {...props} />
        </section>
        )}

        {page === 'roofline' && (
        <section id="roofline" className="article page-body">
          <h2>Memory or compute</h2>
          <p>Each part against the ridge point of the T4 in {config.id}. Select a row to show it on the model.</p>
          <Roofline {...props} />
        </section>
        )}

        {page === 'components' && (
        <section id="components" className="article page-body">
          <h2>All components</h2>
          <ComponentTable profile={profile} selected={selected} select={select} />
        </section>
        )}

        {page === 'methods' && (
        <section id="methods" className="article page-body">
          <h2>How it was measured</h2>
          <Methods {...props} />
        </section>
        )}
      </main>
    </div>
  )
}
