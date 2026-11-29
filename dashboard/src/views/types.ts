import type { ComponentId } from '../components/info'
import type { ComponentRank, Config, Dataset, Profile } from '../data/types'

export interface ViewProps {
  data: Dataset
  config: Config
  profile: Profile
  ranks: Record<string, ComponentRank>
  selected: ComponentId
  select: (id: ComponentId) => void
  /** Open another view on a given configuration and component. */
  show: (configId: string, component: ComponentId, view: string) => void
}
