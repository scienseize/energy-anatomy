import { expect, test } from 'vitest'
import configs from '../../../anatomy/data/export/configs.json'
import profile from '../../../anatomy/data/export/profile.json'
import { COMPONENTS } from '../components/info'
import { operations, size } from './ops'
import { verdict } from './verdict'

const config = configs.find((c) => c.id === 'pythia-160m/2048/fp16')!

test('the attention score tensor has one score per token pair per head', () => {
  const [scores] = operations('attn_core', config)
  expect(scores.shape).toEqual([4, 12, 2048, 2048])
  expect(size(scores.shape)).toBe(201326592)
})

test('every component opens up in every configuration with whole-number shapes', () => {
  for (const c of configs)
    for (const { id } of COMPONENTS)
      for (const o of operations(id, c)) expect(Number.isInteger(size(o.shape)), `${c.id} ${id}`).toBe(true)
})

test('the verdict follows the sign and the spread', () => {
  const p = profile.find((x) => x.config === config.id)!.components
  expect(verdict(p.attn_core, 193).wasteful).toBe(true)
  expect(verdict(p.mlp, 193).headline).toBe('Not wasteful in this configuration')
  expect(verdict({ ...p.mlp, c3_med: 0.3, c2: 0.299, c3_iqr: 0.01 }, 193).headline).toBe('Too close to call')
})
