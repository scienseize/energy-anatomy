import { Anatomy } from './Anatomy'
import { Decision } from './Decision'
import { Methods } from './Methods'
import { Roofline } from './Roofline'

export const VIEWS = [
  {
    id: 'anatomy',
    title: 'Anatomy',
    heading: 'Where the energy goes',
    lede: 'One forward and backward pass. Select a component to compare its energy with its arithmetic.',
    inspect: true,
    Body: Anatomy,
  },
  {
    id: 'roofline',
    title: 'Roofline',
    heading: 'Memory or compute',
    lede: 'Each component against the ridge point of the GPU. Select a row for its details.',
    inspect: true,
    Body: Roofline,
  },
  {
    id: 'decision',
    title: 'Decision rule',
    heading: 'Does the hypothesis hold',
    lede: 'The test for each memory-bound component across all configurations. Select a bar for its details.',
    inspect: true,
    Body: Decision,
  },
  {
    id: 'methods',
    title: 'Methods',
    heading: 'How it was measured',
    lede: 'Provenance of the exported run, and the files behind every number here.',
    inspect: false,
    Body: Methods,
  },
]
