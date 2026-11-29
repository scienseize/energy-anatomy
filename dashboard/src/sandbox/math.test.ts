import { expect, test } from 'vitest'
import { swap, whatIf } from './math'

const base = { a: 0.5, b: 0.3, c: 0.2 }

test('a hypothetical cut keeps the shares summing to one', () => {
  const { shares, saving } = whatIf(base, 'a', 0.5)
  expect(saving).toBeCloseTo(0.25)
  expect(shares.a).toBeCloseTo(1 / 3)
  expect(shares.a + shares.b + shares.c).toBeCloseTo(1)
  expect(whatIf(base, 'a', 0).shares).toEqual(base)
})

test('a swap rescales the others and replaces the swapped part', () => {
  // a (half the energy) becomes a part using 0.3 units: new total 0.8, saving 20%.
  const out = swap(base, ['a'], 'a', 20, 0.375)
  expect(out.a).toBeCloseTo(0.375)
  expect(out.b).toBeCloseTo(0.375)
  expect(out.a + out.b + out.c).toBeCloseTo(1)
})

test('a joint swap empties the other replaced part', () => {
  const out = swap(base, ['b', 'c'], 'c', 25, 1 / 3)
  expect(out.b).toBe(0)
  expect(out.a + out.b + out.c).toBeCloseTo(1)
})
