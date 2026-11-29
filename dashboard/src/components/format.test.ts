import { expect, test } from 'vitest'
import { pct, points } from './format'

test('shares and waste points', () => {
  expect(pct(0.3614)).toBe('36.1%')
  expect(pct(0.0000009)).toBe('<0.01%')
  expect(pct(0)).toBe('0.00%')
  expect(points(0.0669)).toBe('+6.7 pts')
  expect(points(-0.0031)).toBe('−0.31 pts')
})
