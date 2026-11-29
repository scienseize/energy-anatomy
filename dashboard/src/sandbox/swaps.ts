// What each measured substitution is, and the limits the manuscript states for it (Chapter III, RQ5).
export const SWAPS: Record<string, { name: string; kind: string; caution?: string }> = {
  sdpa_core: { name: 'Memory-efficient attention', kind: 'Same mathematics, different kernel' },
  linear_core: { name: 'Causal linear attention', kind: 'Changes the function' },
  gqa_proj: { name: 'Grouped-query attention', kind: 'Changes the function' },
  factorized_embed: {
    name: 'Factorized embeddings',
    kind: 'Changes the function',
    caution: 'Measured jointly for the input lookup and the output projection. The joint result is drawn on the output projection.',
  },
  rmsnorm: { name: 'RMSNorm, separate operators', kind: 'Changes the function' },
  rmsnorm_fused: { name: 'RMSNorm, fused kernel', kind: 'Changes the function' },
  rope_fused: { name: 'Fused rotary encoding', kind: 'Same mathematics, different kernel' },
  nope: {
    name: 'No positional encoding',
    kind: 'Changes the function',
    caution: 'Computed by removing the measured rotary energy. It was not run.',
  },
}

export function caution(substitution: string, precision: string): string | undefined {
  if (substitution === 'linear_core' && precision === 'fp16')
    return 'The numerical correctness of the FP16 linear-attention runs is unverified.'
  return SWAPS[substitution]?.caution
}
