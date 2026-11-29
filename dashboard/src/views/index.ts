import { Anatomy } from './Anatomy'
import { Findings } from './Findings'
import { Methods } from './Methods'
import { Roofline } from './Roofline'
import { Sandbox } from './Sandbox'

export const VIEWS = [
  {
    id: 'anatomy',
    title: 'Explainer',
    heading: 'Where the energy goes',
    note: 'red taller than blue means waste',
    inspect: false,
    selector: true,
    Body: Anatomy,
  },
  {
    id: 'sandbox',
    title: 'Sandbox',
    heading: 'Change one part',
    note: 'measured swaps first, then your own guesses',
    inspect: false,
    selector: true,
    Body: Sandbox,
  },
  {
    id: 'roofline',
    title: 'Roofline',
    heading: 'Memory or compute',
    note: 'select a row for its details',
    inspect: true,
    selector: true,
    Body: Roofline,
  },
  {
    id: 'findings',
    title: 'Findings',
    heading: 'What the study found',
    note: 'each one opens on the model',
    inspect: false,
    selector: true,
    Body: Findings,
  },
  {
    id: 'methods',
    title: 'Methods',
    heading: 'How it was measured',
    note: 'every number traces to these files',
    inspect: false,
    selector: false,
    Body: Methods,
  },
]
