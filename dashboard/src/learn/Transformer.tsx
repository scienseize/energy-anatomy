import { ComponentTable } from '../components/ComponentTable'
import { num, pct, points } from '../components/format'
import { COMPONENTS, type ComponentId } from '../components/info'
import type { ViewProps } from '../views/types'
import { Eq, Fold } from './Fold'

// Forward-pass mathematics of each measured unit, as built in anatomy/src/anatomy/components.py.
// N = batch × tokens. Backward costs about twice the forward arithmetic and is measured too.
const MATH: Record<ComponentId, { eq: string[]; flops: string; cost: string }> = {
  embed_lookup: {
    eq: ['x_i = E[token_i],   E ∈ ℝ^(V × d)'],
    flops: 'No arithmetic forward: it copies one row per token. The backward pass adds each gradient into its row (one operation per value).',
    cost: 'It moves N × d values and does almost no arithmetic, so nearly all its time is spent on memory.',
  },
  ln: {
    eq: ['μ = mean(x),   σ² = var(x)', 'y = γ ⊙ (x − μ) / √(σ² + ε) + β'],
    flops: 'About 8 operations per value forward and 15 backward (the study’s counting convention). Pythia has 2 per block plus a final one; all are pooled into one unit.',
    cost: 'Every value is read for the statistics and read again to normalize, then written. A few operations per value cannot keep the GPU busy.',
  },
  attn_proj: {
    eq: ['[Q K V] = x W_qkv + b,   W_qkv ∈ ℝ^(d × 3d)', 'out = c W_o + b,   W_o ∈ ℝ^(d × d)'],
    flops: 'Forward 2N·d·3d + 2N·d·d = 8N·d² operations. Matrix products reuse each loaded value about d times.',
    cost: 'Large matrix products: hundreds of operations per byte, above the ridge, so arithmetic sets the pace.',
  },
  rope: {
    eq: ['q′ = q ⊙ cos θ + rotate_half(q) ⊙ sin θ   (same for k)', 'θ(p, i) = p · 10000^(−2i / r),   r = head width / 4'],
    flops: 'About 3 operations per rotated value. The eager version runs as six separate operators, each reading and writing the tensor.',
    cost: 'Little arithmetic on tensors that already exist, and each operator pays its own memory round trip.',
  },
  attn_core: {
    eq: ['S = Q Kᵀ / √(head width)', 'P = softmax(mask(S))', 'O = P V'],
    flops: 'Forward 4·b·h·s²·(head width) operations for the two products, plus about 5 per score for the softmax. The score tensor has b·h·s² values.',
    cost: 'The s × s scores are written, read, rewritten by scale, mask and softmax, then read again. Arithmetic per score is fixed by the head width, so it stays below the ridge as sequences grow, while its share of the work grows with s.',
  },
  mlp: {
    eq: ['h = GELU(x W₁ + b₁),   W₁ ∈ ℝ^(d × 4d)', 'y = h W₂ + b₂,   W₂ ∈ ℝ^(4d × d)', 'GELU(x) = x · Φ(x)'],
    flops: 'Forward 2N·d·4d × 2 = 16N·d² operations, plus about 5 per value for GELU.',
    cost: 'Two large matrix products. It does most of the model’s arithmetic and does it efficiently.',
  },
  out_proj: {
    eq: ['z = x W_U,   W_U ∈ ℝ^(d × V)'],
    flops: 'Forward 2N·d·V operations: one large matrix product against the whole vocabulary.',
    cost: 'Compute-bound like the other matrix products, but it writes N × V logits.',
  },
  loss: {
    eq: ['L = −(1/N) Σ_i log softmax(z_i)[y_i]'],
    flops: 'About 5 operations per logit for the softmax, then one per target.',
    cost: 'It reads all N × V logits for a handful of operations each.',
  },
}

export function Transformer({ data, config, profile, ranks, selected, select }: ViewProps) {
  const d = config.d_model
  return (
    <>
      <p className="lede">
        A transformer turns a sequence of tokens into a prediction of the next token. Pythia, the model family studied
        here, does it in three stages. Every stage is made of the parts below, and each part was measured on its own.
      </p>
      <ol className="stages">
        <li>
          <strong>Embedding.</strong> Each token becomes a vector of {d.toLocaleString('en')} numbers.
        </li>
        <li>
          <strong>Decoder blocks, {config.layers} of them.</strong> Each block lets every token look at the tokens before it
          (attention) and then transforms each token on its own (feedforward). Pythia runs the two side by side and adds
          both to a running total, the residual stream.
        </li>
        <li>
          <strong>Output.</strong> The last vector is scored against all {config.vocab.toLocaleString('en')} vocabulary
          entries, and the loss measures how wrong the guess was.
        </li>
      </ol>
      <Fold title="The notation on this page">
        <p>
          N is the number of tokens in a training step ({config.batch} sequences × {config.seq_len.toLocaleString('en')}{' '}
          tokens = {config.tokens.toLocaleString('en')}). d is the vector width ({d.toLocaleString('en')}), h the number of
          attention heads ({config.heads}), s the sequence length and V the vocabulary size. Numbers on this page follow{' '}
          {config.id}; change the configuration on the Explore page.
        </p>
        <p>
          Operation counts are floating-point operations (FLOPs). A matrix product of an m × k matrix with a k × n matrix
          costs 2mkn. Training runs every part forward and then backward; the backward pass costs about twice the forward
          arithmetic, and the study measured both.
        </p>
      </Fold>

      <h2 className="sub">The eight parts</h2>
      <div className="parts">
        {COMPONENTS.map((c, i) => {
          const p = profile.components[c.id]
          const m = MATH[c.id]
          const r = ranks[c.id]
          return (
            <article key={c.id} className={selected === c.id ? 'part on' : 'part'} onClick={() => select(c.id)}>
              <header>
                <span className="num">{String(i + 1).padStart(2, '0')}</span>
                <h3>{c.name}</h3>
                <span className={r.c4_med > 0 ? 'score hot' : 'score'}>{points(r.c4_med)}</span>
              </header>
              <p>{c.what}</p>
              <p className="muted">
                {pct(p.c3_med)} of the energy, {pct(p.c2)} of the arithmetic, {num(p.c1)} FLOP per byte (
                {p.memory_bound ? 'memory-bound' : 'compute-bound'}).
              </p>
              <Fold title="The mathematics">
                {m.eq.map((e) => (
                  <Eq key={e}>{e}</Eq>
                ))}
                <p>{m.flops}</p>
              </Fold>
              <Fold title="Why it costs what it costs">
                <p>{m.cost}</p>
                <p>
                  In {config.id} it does {num(p.c1)} operations per byte against a ridge of{' '}
                  {num(data.ridge[`${config.id}/${c.id}`])}. Its energy per operation is{' '}
                  {(p.c3_med / p.c2).toLocaleString('en', { maximumFractionDigits: p.c3_med / p.c2 >= 10 ? 0 : 2 })} times
                  the model average.
                </p>
              </Fold>
            </article>
          )
        })}
      </div>

      <h2 className="sub">All parts in {config.id}</h2>
      <ComponentTable profile={profile} selected={selected} select={select} />
    </>
  )
}
