/** Share arithmetic for the sandbox. Shares are fractions of the measured pass energy; changing one
 * part rescales every other share by the new total. The unattributed residual is held fixed. */
export type Shares<K extends string> = Record<K, number>

const scale = <K extends string>(base: Shares<K>, k: number) =>
  Object.fromEntries(Object.entries<number>(base).map(([id, v]) => [id, v / k])) as Shares<K>

/** A measured substitution: `delta` is the saving in percent, `subShare` the substitute's share of
 * the new total, drawn on `host`; the other replaced parts drop to zero. */
export function swap<K extends string>(base: Shares<K>, replaced: NoInfer<K>[], host: NoInfer<K>, delta: number, subShare: number) {
  const out = scale(base, 1 - delta / 100)
  for (const id of replaced) out[id] = 0
  out[host] = subShare
  return out
}

/** A hypothetical cut of `cut` (0 to 1) in one component's energy. `saving` is a fraction of the total. */
export function whatIf<K extends string>(base: Shares<K>, id: NoInfer<K>, cut: number) {
  const saving = cut * base[id]
  const shares = scale(base, 1 - saving)
  shares[id] = (base[id] * (1 - cut)) / (1 - saving)
  return { shares, saving }
}
