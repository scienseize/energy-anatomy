import type { ComponentId } from '../components/info'

// The headline results, as written in Chapter IV of the manuscript.
export const FINDINGS: {
  title: string
  body: string
  config: string
  component: ComponentId
  view: 'anatomy' | 'sandbox'
  detail: string
}[] = [
  {
    title: 'The attention core wastes the most',
    body: 'Its waste score ranged from +0.7 to +31.2 points. It ranked first in 15 configurations and second in the other three, and rose with sequence length.',
    config: 'pythia-160m/2048/fp16',
    component: 'attn_core',
    view: 'anatomy',
    detail:
      'It carried a median of 68% of the model’s positive divergence. Its score was higher in FP16. It used only 1.2 to 5.0 times the average energy per operation, but performed a large and growing share of the arithmetic.',
  },
  {
    title: 'The biggest consumer is not the problem',
    body: 'The feedforward layer used the most energy in 15 of 18 configurations (17.4% to 70.1%), yet used less than its compute share in 15.',
    config: 'pythia-6.9b/512/fp32',
    component: 'mlp',
    view: 'anatomy',
    detail:
      'It performed 35.0% to 63.3% of the arithmetic. Large matrix products keep the GPU busy, so its energy per operation sits below the model average. The compute-bound scores, notably this one at Pythia 6.9B FP32, did not repeat as closely across runs as the memory-bound ones.',
  },
  {
    title: 'The roofline class predicts the sign',
    body: 'In 134 of 144 results the sign of the waste score followed the memory-bound or compute-bound class. All ten exceptions were compute-bound.',
    config: 'pythia-1.4b/1024/fp32',
    component: 'ln',
    view: 'anatomy',
    detail:
      'The four memory-bound parts each passed the decision rule in all 18 configurations. The verdicts held on dynamic energy, under proportional allocation of the residual, and in both earlier runs. The input lookup is the exception to watch: under two pass-level allocations of the residual it passed in only 8 or 9 of 18.',
  },
  {
    title: 'Three small parts are the priority',
    body: 'Positional encoding, layer normalization and the input lookup combine positive waste with low capability under the literature-informed ranking.',
    config: 'pythia-160m/512/fp16',
    component: 'rope',
    view: 'sandbox',
    detail:
      'Their pooled scores were +0.016 (positional encoding), +0.011 (layer normalization) and +0.0004 (input lookup), in that order in all 18 configurations. They used 221 to 860, 13 to 103 and 573 to 2,488 times their compute share. The attention core was the only high-waste, high-capability part.',
  },
  {
    title: 'A better kernel saves energy without new mathematics',
    body: 'Memory-efficient attention saved an estimated 0.79% to 41.54%. Fused rotary encoding saved 0.29% to 3.10%. Both savings held in every configuration.',
    config: 'pythia-160m/2048/fp16',
    component: 'attn_core',
    view: 'sandbox',
    detail:
      'Both kernels compute the same mathematics as the eager baseline. A separate paired test in a Pythia 160M FP16 decoder block measured savings of 21.37% at 512 tokens and 46.92% at 2,048 tokens. Training quality was not evaluated.',
  },
  {
    title: 'For normalization, implementation beats algorithm',
    body: 'RMSNorm written as separate operators cost 0.48% to 4.50% more energy than LayerNorm. Fused RMSNorm changed it by only −0.54% to +0.48%.',
    config: 'pythia-160m/512/fp16',
    component: 'ln',
    view: 'sandbox',
    detail:
      'Replacing LayerNorm with RMSNorm saved almost nothing; writing RMSNorm as separate operators cost energy. For memory-bound parts, fusing the same computation into fewer kernels recovered much of the available saving.',
  },
]
