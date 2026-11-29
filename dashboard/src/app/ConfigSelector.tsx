import type { Config } from '../data/types'

const FIELDS = [
  { key: 'model', label: 'Model' },
  { key: 'seq_len', label: 'Sequence length' },
  { key: 'precision', label: 'Precision' },
] as const

const text = (v: string) => v.replace('pythia-', 'Pythia ').replace(/m$|b$/, (u) => u.toUpperCase()).replace('fp', 'FP')

export function ConfigSelector({
  configs,
  value,
  onChange,
}: {
  configs: Config[]
  value: Config
  onChange: (c: Config) => void
}) {
  return (
    <div className="selector">
      {FIELDS.map(({ key, label }) => (
        <fieldset key={key}>
          <legend>{label}</legend>
          {[...new Set(configs.map((c) => String(c[key])))].map((v) => (
            <label key={v} className="pill">
              <input
                type="radio"
                name={key}
                checked={String(value[key]) === v}
                onChange={() => {
                  const match = configs.find((c) =>
                    FIELDS.every((f) => String(c[f.key]) === (f.key === key ? v : String(value[f.key]))),
                  )
                  if (match) onChange(match)
                }}
              />
              <span>{text(v)}</span>
            </label>
          ))}
        </fieldset>
      ))}
    </div>
  )
}
