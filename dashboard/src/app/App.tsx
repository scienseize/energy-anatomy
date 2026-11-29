import { useEffect, useState } from 'react'
import { COMPONENTS, nameOf, type ComponentId } from '../components/info'
import { Inspector } from '../components/Inspector'
import { load } from '../data/load'
import type { Dataset } from '../data/types'
import { VIEWS } from '../views'
import { pickConfig, toSearch } from './config'
import { ConfigSelector } from './ConfigSelector'

export function App() {
  const [data, setData] = useState<Dataset>()
  const [error, setError] = useState<string>()
  const [url, setUrl] = useState({ search: location.search, hash: location.hash })

  useEffect(() => {
    load().then(setData, (e: Error) => setError(e.message))
    const sync = () => setUrl({ search: location.search, hash: location.hash })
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

  const view = VIEWS.find((v) => `#${v.id}` === url.hash) ?? VIEWS[0]
  useEffect(() => {
    document.title = `${view.title} · Energy anatomy`
  }, [view])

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

  const config = pickConfig(data.configs, url.search)
  const wanted = new URLSearchParams(url.search).get('c')
  const selected: ComponentId = COMPONENTS.find((c) => c.id === wanted)?.id ?? 'attn_core'
  const go = (c = config, component: ComponentId = selected) => {
    const search = toSearch(c, component)
    history.replaceState(null, '', search + location.hash)
    setUrl({ search, hash: location.hash })
  }
  const props = {
    data,
    config,
    profile: data.profile.find((p) => p.config === config.id)!,
    ranks: data.ranking.per_config.find((r) => r.config === config.id)!.components,
    selected,
    select: (id: ComponentId) => go(config, id),
  }

  return (
    <div className={view.inspect ? 'shell with-inspector' : 'shell'}>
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
        <strong className="brand">Energy anatomy</strong>
        {VIEWS.map((v) => (
          <a key={v.id} href={`#${v.id}`} aria-current={v.id === view.id ? 'page' : undefined}>
            {v.title}
          </a>
        ))}
      </nav>
      <main className="card" id="content" tabIndex={-1}>
        <header>
          <h1>{view.heading}</h1>
          <p className="muted">{view.lede}</p>
        </header>
        {view.inspect && <ConfigSelector configs={data.configs} value={config} onChange={(c) => go(c)} />}
        <view.Body {...props} />
        {view.inspect && (
          <p className="peek">
            <span>
              Selected: <strong>{nameOf(selected)}</strong>
            </span>
            <button
              type="button"
              onClick={() => document.getElementById('details')?.scrollIntoView({ block: 'start' })}
            >
              See details
            </button>
          </p>
        )}
      </main>
      {view.inspect && <Inspector {...props} />}
    </div>
  )
}
