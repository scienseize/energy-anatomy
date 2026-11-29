import type { ComponentId } from '../components/info'
import type { Config, Dataset, Swap } from '../data/types'
import { swap, whatIf } from './math'

/** What the reader is trying: nothing, a measured substitution, or a hypothetical cut. */
export interface Change {
  kind: 'none' | 'swap' | 'whatif'
  id: ComponentId
  sub: string
  cut: number
}

export interface Outcome {
  energy: Record<ComponentId, number>
  /** Percent of pass energy saved; negative means it cost more. */
  saving: number
  swap?: Swap
}

export const swapsFor = (data: Dataset, config: Config, id: ComponentId) =>
  data.sandbox.swaps.filter((s) => s.config === config.id && s.replaces.includes(id))

export function apply(data: Dataset, config: Config, base: Record<ComponentId, number>, change: Change): Outcome {
  if (change.kind === 'swap') {
    const s = swapsFor(data, config, change.id).find((x) => x.substitution === change.sub)
    if (s) {
      const replaced = s.replaces as ComponentId[]
      // A joint swap is drawn on its last replaced part; the others drop to zero.
      const energy = swap(base, replaced, replaced[replaced.length - 1], s.delta_pct_med, s.sub_c3_med)
      return { energy, saving: s.delta_pct_med, swap: s }
    }
  }
  if (change.kind === 'whatif') {
    const r = whatIf(base, change.id, change.cut / 100)
    return { energy: r.shares, saving: r.saving * 100 }
  }
  return { energy: base, saving: 0 }
}
