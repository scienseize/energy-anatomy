// The operations inside each unit, with real tensor shapes for the chosen configuration.
// Mirrors anatomy/src/anatomy/components.py and units.py.
import type { ComponentId } from '../components/info'
import type { Config } from '../data/types'

export interface Op {
  name: string
  shape: number[]
  axes: string
  note: string
}

export function operations(id: ComponentId, c: Config): Op[] {
  const [b, s, d, h, v] = [c.batch, c.seq_len, c.d_model, c.heads, c.vocab]
  const hd = d / h
  const r = Math.floor(hd * 0.25) // Pythia rotates a quarter of each head
  const op = (name: string, shape: number[], axes: string, note: string): Op => ({ name, shape, axes, note })
  const hidden = [b, s, d]
  const H = 'batch × tokens × width'
  const S = 'batch × heads × tokens × tokens'
  switch (id) {
    case 'embed_lookup':
      return [
        op('Token ids', [b, s], 'batch × tokens', 'One integer per token.'),
        op('Gather rows', hidden, H, `Copy one row per token from a table of ${v.toLocaleString('en')} rows.`),
      ]
    case 'ln':
      return [
        op('Input', hidden, H, 'Read every value of the hidden state.'),
        op('Mean and variance', [b, s, 1], 'batch × tokens × 1', 'Reduce each vector to two statistics.'),
        op('Normalize, scale, shift', hidden, H, 'Read every value again and write a new tensor.'),
      ]
    case 'attn_proj':
      return [
        op('Input', hidden, H, 'The normalized hidden state.'),
        op('Query, key, value layer', [b, s, 3 * d], 'batch × tokens × 3 × width', 'One matrix product, d to 3d.'),
        op('Attention context', hidden, H, 'Comes back from the attention core.'),
        op('Output layer', hidden, H, 'One matrix product, d to d.'),
      ]
    case 'rope':
      return [
        op('Query and key', [2, b, h, s, hd], '2 × batch × heads × tokens × head', 'Both tensors enter from memory.'),
        op('Rotary slice', [2, b, h, s, r], '2 × batch × heads × tokens × rotated', `Only ${r} of ${hd} values per head rotate.`),
        op('Times cos and sin', [2, b, h, s, r], '2 × batch × heads × tokens × rotated', 'Separate multiply, swap and add operators, each writing a tensor.'),
        op('Join back', [2, b, h, s, hd], '2 × batch × heads × tokens × head', 'Concatenate with the untouched values.'),
      ]
    case 'attn_core':
      return [
        op('Q × K transposed', [b, h, s, s], S, 'One score for every pair of tokens. This grows with the square of sequence length.'),
        op('Scale', [b, h, s, s], S, 'Every score is read and written once more.'),
        op('Causal mask', [b, h, s, s], S, 'Scores that look ahead are overwritten.'),
        op('Softmax', [b, h, s, s], S, 'Scores become weights, in another full tensor.'),
        op('Weights × V', [b, h, s, hd], 'batch × heads × tokens × head', 'Weighted sum of the values.'),
        op('Merge heads', hidden, H, 'Back to the width of the model.'),
      ]
    case 'mlp':
      return [
        op('Input', hidden, H, 'The normalized hidden state.'),
        op('Widen', [b, s, 4 * d], 'batch × tokens × 4 × width', 'One matrix product, d to 4d.'),
        op('GELU', [b, s, 4 * d], 'batch × tokens × 4 × width', 'Elementwise activation.'),
        op('Narrow', hidden, H, 'One matrix product, 4d to d.'),
      ]
    case 'out_proj':
      return [
        op('Final hidden state', hidden, H, 'Output of the last block.'),
        op('Logits', [b, s, v], 'batch × tokens × vocabulary', 'One large matrix product, d to the vocabulary size.'),
      ]
    case 'loss':
      return [
        op('Logits', [b, s, v], 'batch × tokens × vocabulary', 'Every logit is read.'),
        op('Log softmax', [b, s, v], 'batch × tokens × vocabulary', 'A softmax across the whole vocabulary.'),
        op('Pick targets', [b, s], 'batch × tokens', 'Keep the score of the correct token.'),
        op('Mean', [1], 'one number', 'The training loss.'),
      ]
  }
}

export const size = (shape: number[]) => shape.reduce((a, n) => a * n, 1)

export const short = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n.toLocaleString('en')
