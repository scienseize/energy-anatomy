import { COMPONENTS, type ComponentId } from '../components/info'
import type { Profile } from '../data/types'

const pick = <T>(profile: Profile, read: (c: Profile['components'][string]) => T) =>
  Object.fromEntries(COMPONENTS.map((c) => [c.id, read(profile.components[c.id])])) as Record<ComponentId, T>

export const shares = (p: Profile) => ({
  energy: pick(p, (c) => c.c3_med),
  compute: pick(p, (c) => c.c2),
  memory: pick(p, (c) => c.memory_bound),
})
