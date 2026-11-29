import { expect, test } from 'vitest'
import configs from '../../../anatomy/data/export/configs.json'
import meta from '../../../anatomy/data/export/meta.json'
import profile from '../../../anatomy/data/export/profile.json'
import ranking from '../../../anatomy/data/export/ranking.json'
import sandbox from '../../../anatomy/data/export/sandbox.json'
import { pickConfig } from '../app/config'
import analytical from '../../../anatomy/data/derived/analytical.csv?raw'
import { check, parseRidge } from './load'
import type { Dataset } from './types'

const data = { configs, profile, ranking, meta, sandbox, ridge: parseRidge(analytical) } as unknown as Dataset

test('committed export passes the guard', () => {
  expect(check(data).configs).toHaveLength(18)
})

test('guard rejects a missing profile', () => {
  expect(() => check({ ...data, profile: data.profile.slice(1) })).toThrow('profile.json is missing')
})

test('config comes from the URL, with a fallback', () => {
  expect(pickConfig(data.configs, '?m=pythia-6.9b&s=2048&p=fp16').id).toBe('pythia-6.9b/2048/fp16')
  expect(pickConfig(data.configs, '?m=nope').id).toBe(data.configs[0].id)
})

test('every profiled component has a ridge that matches its memory-bound flag', () => {
  for (const { config, components } of data.profile)
    for (const [name, c] of Object.entries(components)) {
      const ridge = data.ridge[`${config}/${name}`]
      expect(ridge, `${config}/${name}`).toBeGreaterThan(0)
      expect(c.c1 < ridge, `${config}/${name}`).toBe(c.memory_bound)
    }
})
