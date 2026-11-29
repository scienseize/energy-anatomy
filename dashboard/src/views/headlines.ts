import type { ComponentId } from '../components/info'

// The headline results, as written in Chapter IV of the manuscript.
export const FINDINGS: {
  title: string
  body: string
  config: string
  component: ComponentId
  view: 'anatomy' | 'sandbox'
}[] = [
  {
    title: 'The attention core wastes the most',
    body: 'Its waste score ranged from +0.7 to +31.2 points. It ranked first in 15 configurations and second in the other three, and rose with sequence length.',
    config: 'pythia-160m/2048/fp16',
    component: 'attn_core',
    view: 'anatomy',
  },
  {
    title: 'The biggest consumer is not the problem',
    body: 'The feedforward layer used the most energy in 15 of 18 configurations (17.4% to 70.1%), yet used less than its compute share in 15.',
    config: 'pythia-6.9b/512/fp32',
    component: 'mlp',
    view: 'anatomy',
  },
  {
    title: 'The roofline class predicts the sign',
    body: 'In 134 of 144 results the sign of the waste score followed the memory-bound or compute-bound class. All ten exceptions were compute-bound.',
    config: 'pythia-1.4b/1024/fp32',
    component: 'ln',
    view: 'anatomy',
  },
  {
    title: 'Three small parts are the priority',
    body: 'Positional encoding, layer normalization and the input lookup combine positive waste with low capability under the literature-informed ranking.',
    config: 'pythia-160m/512/fp16',
    component: 'rope',
    view: 'sandbox',
  },
  {
    title: 'A better kernel saves energy without new mathematics',
    body: 'Memory-efficient attention saved an estimated 0.79% to 41.54%. Fused rotary encoding saved 0.29% to 3.10%. Both savings held in every configuration.',
    config: 'pythia-160m/2048/fp16',
    component: 'attn_core',
    view: 'sandbox',
  },
  {
    title: 'For normalization, implementation beats algorithm',
    body: 'RMSNorm written as separate operators cost 0.48% to 4.50% more energy than LayerNorm. Fused RMSNorm changed it by only −0.54% to +0.48%.',
    config: 'pythia-160m/512/fp16',
    component: 'ln',
    view: 'sandbox',
  },
]
