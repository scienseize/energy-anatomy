import type { Config } from '../data/types'

/** The selected config and component live in the URL (?m=&s=&p=&c=) so every view is linkable. */
export function pickConfig(configs: Config[], search: string): Config {
  const q = new URLSearchParams(search)
  return (
    configs.find((c) => c.model === q.get('m') && String(c.seq_len) === q.get('s') && c.precision === q.get('p')) ??
    configs[0]
  )
}

export function toSearch(c: Config, component: string): string {
  return `?${new URLSearchParams({ m: c.model, s: String(c.seq_len), p: c.precision, c: component })}`
}
