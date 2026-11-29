import { num, pct, points } from '../components/format'
import type { ComponentProfile } from '../data/types'

/** Plain-language reading of one component's numbers. */
export function verdict(p: ComponentProfile, ridge: number) {
  const waste = p.c3_med - p.c2
  // A waste score inside its own spread across passes does not clear the study's second test.
  const solid = Math.abs(waste) > p.c3_iqr
  const times = p.c3_med / p.c2
  const headline = !solid
    ? 'Too close to call'
    : waste > 0
      ? 'Wasteful in this configuration'
      : 'Not wasteful in this configuration'
  const share = `It takes ${pct(p.c3_med)} of the energy and does ${pct(p.c2)} of the arithmetic, a difference of ${points(waste)}.`
  const ratio =
    waste > 0
      ? `That is ${times >= 10 ? Math.round(times).toLocaleString('en') : times.toFixed(1)} times its share of the arithmetic.`
      : 'It uses less energy than its share of the arithmetic.'
  const roofline = p.memory_bound
    ? `It does ${num(p.c1)} operations per byte moved. The GPU needs ${num(ridge)} to stay busy, so this part waits on memory.`
    : `It does ${num(p.c1)} operations per byte moved, above the ${num(ridge)} the GPU needs, so arithmetic sets its speed.`
  const spread = solid ? '' : ' The difference is no larger than the spread across passes.'
  return { headline, wasteful: solid && waste > 0, text: `${share} ${ratio}${spread}`, roofline }
}
