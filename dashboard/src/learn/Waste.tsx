import { num, pct, points } from '../components/format'
import { COMPONENTS, nameOf } from '../components/info'
import type { ViewProps } from '../views/types'
import { Eq, Fold } from './Fold'

export function Waste({ data, config, profile, selected }: ViewProps) {
  const p = profile.components[selected]
  const ratio = (id: string) => profile.components[id].c3_med / profile.components[id].c2
  const lookup = profile.components.embed_lookup
  const core = profile.components.attn_core
  const sumC3 = COMPONENTS.reduce((a, c) => a + profile.components[c.id].c3_med, 0)
  const rule = data.ranking.decision_rule
  return (
    <>
      <p className="lede">
        Think of a training step as a bill. Each part of the model does some share of the work and pays some share of the
        bill. The waste score asks one question: does a part pay more of the bill than its share of the work?
      </p>

      <h2 className="sub">Step 1. Share of the work</h2>
      <p>Count the arithmetic each part does in one training step, and divide by the whole model’s arithmetic.</p>
      <Eq>C2 = FLOPs of the part / FLOPs of the model</Eq>
      <Fold title="How the operations were counted">
        <p>
          Nothing was counted by hand. Each part ran one forward and backward step on PyTorch’s shape-only meta device,
          and every operator it issued was intercepted. A matrix product of m × k by k × n counts 2mkn. Elementwise
          operators count a fixed number per value (for example 5 for a softmax, 8 for a layer norm). An operator with no
          rule stops the count, so nothing is silently counted as zero.
        </p>
        <p>The shares of the eight parts sum to 1 by construction.</p>
      </Fold>

      <h2 className="sub">Step 2. Share of the bill</h2>
      <p>Measure the GPU energy each part uses, and divide by the energy of the whole training step.</p>
      <Eq>C3 = energy of the part / energy of the model</Eq>
      <Fold title="How the energy was measured">
        <p>
          Each part ran alone on an NVIDIA T4 at full model size. The GPU’s own energy counter (read through Zeus) was
          read before and after a window of at least 2 seconds of repeated forward and backward passes. Ten such passes
          give ten measurements per part.
        </p>
        <p>The model’s energy is built from the same measurements:</p>
        <Eq>E_model = L × E_block + E_lookup + E_final norm + E_output + E_loss</Eq>
        <p>
          A whole decoder block was measured as one unit, so the parts inside it do not have to add up exactly. What is
          left over is the unattributed energy, {pct(profile.unattributed.c3_med)} in {config.id}.
        </p>
      </Fold>

      <h2 className="sub">Step 3. The difference</h2>
      <Eq>
        waste score C4 = C3 − C2
      </Eq>
      <p>
        For {nameOf(selected).toLowerCase()} in {config.id}: {pct(p.c3_med)} − {pct(p.c2)} ={' '}
        <strong>{points(p.c3_med - p.c2)}</strong>. Positive means it pays more of the bill than its share of the work.
      </p>

      <h2 className="sub">Why something this simple works</h2>
      <Fold title="It is a ratio in disguise">
        <p>
          Write each part’s energy as its operations times its energy per operation, e. The model as a whole has an
          average energy per operation, ē. Then:
        </p>
        <Eq>C3 = C2 × e / ē,   so   C4 = C2 × (e / ē − 1)</Eq>
        <p>
          The score is positive exactly when a part spends more energy per operation than the model’s average. The
          bracket says how inefficient the part is; C2 says how much arithmetic that inefficiency applies to.
        </p>
      </Fold>
      <Fold title="Why a difference, not a ratio">
        <p>
          The ratio e / ē alone would crown the tiniest parts. In {config.id} the input lookup spends{' '}
          {Math.round(ratio('embed_lookup')).toLocaleString('en')} times the average energy per operation, yet uses only{' '}
          {pct(lookup.c3_med)} of the energy. The attention core is only {ratio('attn_core').toFixed(1)} times the average,
          but uses {pct(core.c3_med)}.
        </p>
        <p>
          The difference weighs inefficiency by size, so its units are a share of the bill: the attention core’s{' '}
          {points(core.c3_med - core.c2)} is energy actually at stake, while the lookup’s{' '}
          {points(lookup.c3_med - lookup.c2)} is not.
        </p>
      </Fold>
      <Fold title="Why the scores add up to minus the leftover">
        <Eq>Σ C4 = Σ C3 − Σ C2 = (1 − unattributed) − 1 = − unattributed</Eq>
        <p>
          In {config.id} the eight energy shares sum to {pct(sumC3)}. So the score is relative: one part’s waste is
          another part’s efficiency. It shows where energy is out of proportion. It does not measure energy that could
          be removed outright, which is why the study calls it diagnostic.
        </p>
      </Fold>
      <Fold title="Why the roofline predicts the sign">
        <p>A GPU has a peak arithmetic rate P and a peak memory bandwidth B. A part’s arithmetic intensity is</p>
        <Eq>C1 = FLOPs / bytes moved,   ridge = P / B</Eq>
        <p>and its time is set by whichever limit it hits first:</p>
        <Eq>t̂ = max(FLOPs / P, bytes / B)</Eq>
        <p>
          Below the ridge, bytes set the time. The GPU still draws power while it waits on memory, but no arithmetic
          happens, so energy per operation rises and C4 turns positive. That is the study’s hypothesis.{' '}
          {nameOf(selected)} in {config.id} does {num(p.c1)} FLOP per byte against a ridge of{' '}
          {num(data.ridge[`${config.id}/${selected}`])}.
        </p>
      </Fold>

      <h2 className="sub">The test</h2>
      <p>
        A memory-bound part supports the hypothesis when, in a strict majority of the configurations where it is
        memory-bound, its median score over the ten passes is above zero and above its own spread across passes.
      </p>
      <Fold title="The rule in full, and the result">
        <Eq>median(C4) &gt; 0   and   median(C4) &gt; IQR(C4)</Eq>
        <p>
          The spread is the interquartile range of the ten passes. Requiring the median to clear it keeps measurement
          noise from counting as waste.
        </p>
        <ul>
          {rule.map((r) => (
            <li key={r.component}>
              {nameOf(r.component)}: {r.both} of {r.memory_bound} memory-bound configurations, {r.verdict}.
            </li>
          ))}
        </ul>
      </Fold>

      <h2 className="sub">What the score does not say</h2>
      <p>
        It does not say a part is unimportant. A high score marks where energy is out of proportion; whether to change
        that part depends on what it contributes to the model. The study weighs this with published ablation evidence,
        and the Explore page shows that evidence next to each change.
      </p>
    </>
  )
}
