/** A share in [0, 1] as a percent. */
export function pct(x: number): string {
  const v = x * 100
  if (v !== 0 && Math.abs(v) < 0.01) return '<0.01%'
  return `${v.toFixed(Math.abs(v) < 1 ? 2 : 1)}%`
}

/** A waste score (share difference) in signed percentage points. */
export function points(x: number): string {
  const v = x * 100
  const digits = Math.abs(v) < 1 ? 2 : 1
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)} pts`
}

export const num = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 1 ? x.toFixed(2) : x.toPrecision(2))
