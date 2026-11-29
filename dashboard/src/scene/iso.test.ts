import { expect, test } from 'vitest'
import { box, projector, TILT } from './iso'

test('with no turn, x goes right, y comes forward and z goes up', () => {
  const p = projector(0, 100, 0, 0)
  expect(p.at(1, 0)).toEqual([100, 0])
  expect(p.at(0, 1)[1]).toBeCloseTo(100 * TILT)
  expect(p.at(0, 0, 40)).toEqual([0, -40])
  expect(p.depth(0, 1)).toBeGreaterThan(p.depth(0, 0))
})

test('a turned box shows two sides, a straight one shows one', () => {
  expect(box(projector(0, 100, 0, 0), 0, 0, 0.2, 0, 10).sides).toHaveLength(1)
  expect(box(projector(25, 100, 0, 0), 0, 0, 0.2, 0, 10).sides).toHaveLength(2)
})
