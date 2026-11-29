// Shapes of anatomy/data/export/*.json (written by anatomy/src/anatomy/export.py).

export interface Config {
  id: string
  model: string
  params: number
  non_embedding_params: number
  layers: number
  d_model: number
  heads: number
  vocab: number
  seq_len: number
  batch: number
  tokens: number
  precision: string
  profiled: boolean
}

export interface ComponentProfile {
  c1: number
  c2: number
  memory_bound: boolean
  c3_med: number
  c3_iqr: number
  c3_dyn_med: number
  energy_per_flop_j: number
  power_w_med: number
}

export interface ComponentRank {
  c4_med: number
  c4_iqr: number
  c4_dyn_med: number
  rank_c4: number
}

export interface Profile {
  config: string
  components: Record<string, ComponentProfile>
  unattributed: { c3_med: number; c3_iqr: number }
}

export interface Ranking {
  per_config: { config: string; components: Record<string, ComponentRank> }[]
  decision_rule: {
    component: string
    configs: number
    memory_bound: number
    c4_pos: number
    c4_above_iqr: number
    both: number
    verdict: string
  }[]
  capability: Record<string, string | number | null>[]
  rank_shifts: Record<string, string | number | null>[]
}

export interface Meta {
  exported_at: string
  code_git_sha: string
  gpu: string
  measurement: { run_ids: string[]; torch: string; cuda: string; driver: string; passes: number }
  notes: string
}

export interface Swap {
  config: string
  substitution: string
  replaces: string[]
  n_passes: number
  e_total_base_j: number
  e_total_sub_j: number
  delta_pct_med: number
  delta_pct_iqr: number
  replaced_c3_med: number
  sub_c3_med: number
}

export interface Sandbox {
  swaps: Swap[]
  substitutions: Record<string, { mechanism: string; source: string; published_metric: string; published_value: string }>
}

export interface Dataset {
  sandbox: Sandbox
  configs: Config[]
  profile: Profile[]
  ranking: Ranking
  meta: Meta
  /** Ridge point in FLOP/byte, keyed `${config}/${component}`, from data/derived/analytical.csv. */
  ridge: Record<string, number>
}
