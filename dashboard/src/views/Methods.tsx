import { FILES } from '../data/load'
import { Fold } from '../learn/Fold'
import type { ViewProps } from './types'

export function Methods({ data }: ViewProps) {
  const m = data.meta.measurement
  return (
    <>
      <dl className="facts">
        <dt>GPU</dt>
        <dd>{data.meta.gpu}</dd>
        <dt>Measurement run</dt>
        <dd>{m.run_ids.join(', ')}</dd>
        <dt>Measured passes</dt>
        <dd>{m.passes.toLocaleString('en')}</dd>
        <dt>Software</dt>
        <dd>
          PyTorch {m.torch}, CUDA {m.cuda}, driver {m.driver}
        </dd>
        <dt>Exported from commit</dt>
        <dd>{data.meta.code_git_sha}</dd>
      </dl>
      <p>{data.meta.notes}</p>
      <h2 className="sub">One measurement, step by step</h2>
      <p>
        Every part of every configuration, 15 units in all including the substitutions and the whole block, went through
        the same protocol on a Kaggle T4.
      </p>
      <Fold title="1. Warm the GPU up first">
        <p>
          Each session starts with large matrix products in 30-second steps until the temperature changes by less than
          1 °C, for at most 5 minutes. Every measurement then sees the hot, steady state a real training run sits in.
        </p>
      </Fold>
      <Fold title="2. Keep the cache from helping">
        <p>
          Inputs rotate between several independent sets, together larger than four times the 4 MB L2 cache, so no
          repetition finds its inputs already cached. Twenty warm-up iterations are discarded.
        </p>
      </Fold>
      <Fold title="3. Make each window long enough">
        <p>
          A short probe times one repetition, then the repetition count is set so each window lasts at least 2 seconds,
          with a 10% margin. Short windows make the energy counter unreliable.
        </p>
      </Fold>
      <Fold title="4. Measure ten passes">
        <p>
          Each pass synchronizes the GPU, reads the NVML energy counter through Zeus, runs the repetitions forward and
          backward, synchronizes again and reads the counter. Gradients are cleared every repetition, so each does the
          same work. Clock speed, temperature and throttling are logged alongside.
        </p>
      </Fold>
      <Fold title="5. Record the idle floor">
        <p>
          A 10-second idle window runs at the start of each session and every 30 minutes. Shares use total energy; the
          idle-corrected (dynamic) energy is an appendix check, and the conclusions held on it.
        </p>
      </Fold>
      <Fold title="6. Repeat on other GPUs">
        <p>
          The full grid ran three times on three different T4s. Run 3 is the main dataset; runs 1 and 2 check
          repeatability. Absolute joules differ between GPUs, which is why the study compares shares.
        </p>
      </Fold>
      <h2 className="sub">Limits</h2>
      <p>
        Parts were measured one at a time with random weights on a single, power-capped GPU type, not inside a full
        training run. The results describe that benchmark. Training quality was not evaluated.
      </p>
      <h2 className="sub">Download the results</h2>
      <ul>
        {[...FILES.map((f) => `${f}.json`), 'analytical.csv'].map((f) => (
          <li key={f}>
            <a href={`${import.meta.env.BASE_URL}data/${f}`} download>
              {f}
            </a>
          </li>
        ))}
      </ul>
    </>
  )
}
