import { FILES } from '../data/load'
import type { ViewProps } from './types'

export function Methods({ data }: ViewProps) {
  const m = data.meta.measurement
  return (
    <>
      <dl className="facts">
        <dt>GPU</dt>
        <dd>{data.meta.gpu}</dd>
        <dt>Measurement run</dt>
        <dd>{m.run_ids.join(', ')}</dd>
        <dt>Measured passes</dt>
        <dd>{m.passes.toLocaleString('en')}</dd>
        <dt>Software</dt>
        <dd>
          PyTorch {m.torch}, CUDA {m.cuda}, driver {m.driver}
        </dd>
        <dt>Exported from commit</dt>
        <dd>{data.meta.code_git_sha}</dd>
      </dl>
      <p>{data.meta.notes}</p>
      <h2>Download the results</h2>
      <ul>
        {[...FILES.map((f) => `${f}.json`), 'analytical.csv'].map((f) => (
          <li key={f}>
            <a href={`${import.meta.env.BASE_URL}data/${f}`} download>
              {f}
            </a>
          </li>
        ))}
      </ul>
    </>
  )
}
