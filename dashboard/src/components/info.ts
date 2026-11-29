// Component names and plain descriptions, in data-flow order (DESIGN.md section 4).
export const COMPONENTS = [
  {
    id: 'embed_lookup',
    name: 'Input lookup',
    what: 'Gathers one row of the embedding table for each input token.',
    idea: 'Almost no arithmetic. The work is moving rows from memory.',
  },
  {
    id: 'ln',
    name: 'Layer norm',
    what: 'Normalizes each hidden vector. Two per block plus a final one, pooled into one unit (2L + 1 instances).',
    idea: 'A few operations per value, but every value is read and written.',
  },
  {
    id: 'attn_proj',
    name: 'Attention projections',
    what: 'The fused query, key and value layer (d to 3d) and the output layer (d to d).',
    idea: 'Dense matrix products reuse each value many times.',
  },
  {
    id: 'rope',
    name: 'Rotary encoding',
    what: 'Rotates part of each query and key head by position.',
    idea: 'Elementwise work on tensors that already sit in memory.',
  },
  {
    id: 'attn_core',
    name: 'Attention core',
    what: 'Query times key, causal mask, softmax, then times value, run as eager operations.',
    idea: 'Builds a score matrix that grows with the square of sequence length.',
  },
  {
    id: 'mlp',
    name: 'Feedforward',
    what: 'A d to 4d layer, GELU, then a 4d to d layer.',
    idea: 'Most of the arithmetic in the model happens here.',
  },
  {
    id: 'out_proj',
    name: 'Output projection',
    what: 'Maps each hidden vector to one logit per vocabulary entry.',
    idea: 'One large matrix product per token.',
  },
  {
    id: 'loss',
    name: 'Loss',
    what: 'Cross-entropy over the logits, forward and backward.',
    idea: 'A softmax across the whole vocabulary with little arithmetic per byte.',
  },
] as const

export type ComponentId = (typeof COMPONENTS)[number]['id']

// Labels short enough to sit under a tile. Panels use the full names.
export const SHORT: Partial<Record<ComponentId, string>> = {
  attn_proj: 'Projections',
  rope: 'Rotary',
  attn_core: 'Attention',
  out_proj: 'Out projection',
}

export const nameOf = (id: string) => COMPONENTS.find((c) => c.id === id)?.name ?? id
