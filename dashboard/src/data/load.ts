import type { Dataset } from './types'

export const FILES = ['configs', 'profile', 'ranking', 'meta', 'sandbox'] as const

/** Fail loudly if the export files do not cover the same configs. */
export function check(d: Dataset): Dataset {
  if (!d.configs?.length) throw new Error('configs.json has no configs')
  for (const { id } of d.configs) {
    if (!d.profile?.some((p) => p.config === id)) throw new Error(`profile.json is missing ${id}`)
    if (!d.ranking?.per_config?.some((r) => r.config === id)) throw new Error(`ranking.json is missing ${id}`)
  }
  if (!d.meta?.gpu) throw new Error('meta.json has no gpu')
  if (!d.sandbox?.swaps?.length) throw new Error('sandbox.json has no measured swaps')
  return d
}

export function parseRidge(csv: string): Record<string, number> {
  const [head, ...rows] = csv.trim().split(/\r?\n/).map((line) => line.split(','))
  const col = (name: string) => {
    const i = head.indexOf(name)
    if (i < 0) throw new Error(`analytical.csv has no ${name} column`)
    return i
  }
  const [m, s, p, c, r] = ['model', 'seq_len', 'precision', 'component', 'ridge'].map(col)
  return Object.fromEntries(rows.map((x) => [`${x[m]}/${x[s]}/${x[p]}/${x[c]}`, Number(x[r])]))
}

async function get(file: string): Promise<Response> {
  const res = await fetch(`${import.meta.env.BASE_URL}data/${file}`)
  if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`)
  return res
}

export async function load(): Promise<Dataset> {
  const parts = await Promise.all(
    FILES.map(async (name) => [name, await (await get(`${name}.json`)).json()] as const),
  )
  const ridge = parseRidge(await (await get('analytical.csv')).text())
  return check({ ...Object.fromEntries(parts), ridge } as unknown as Dataset)
}
