# Chapter IV draft: Summary, Conclusions, and Recommendations

**Applied to the Google Doc on 2026-10-30 after Bill approved it (all open questions kept as drafted)**, in place of the template sentence under the Chapter IV heading; text verified paragraph by paragraph against this file, headings set as Heading 2 to match Chapter III, the three lists numbered 1-5, 1-5 and 1-13, rendered pages 86-94 checked. Revised in the Doc on 2026-11-03 after the manuscript audit (docs/manuscript_audit.md items 3.33, 3.35, 3.41, 3.43-3.48); this file matches. Draft, 2026-10-28. Every number is taken from Chapter III as it stands in the manuscript (read 2026-10-28), so nothing here is new; the trace at the end gives the Chapter III location of each. Same conventions as the Chapter III drafts: no new citations, results stated for run 3 unless marked, configurations named as model, sequence length, precision.

## Open questions for Bill

1. **Dashboard.** The abstract and Phase 7 promise an interactive dashboard. `data/export/*.json` exists, but this repo does not show whether the dashboard is built and checked against the Chapter III tables. The Summary below says it presents the profile; drop that sentence or reword it to "will present" if it is not released by Oct 30.
2. **Recommendations by audience.** The draft groups recommendations into three audiences (model developers, researchers using the framework, future research). Keep, or a single numbered list?
3. **Citations.** Chapter IV is drafted without citations, since every claim restates a Chapter III result. Add any back?
4. **Abstract.** The abstract still reads "Profiling results are being analyzed" and "will be compared". Not part of Chapter IV, but it now contradicts it; I can draft the replacement next.

---

## Draft text

### Summary

This study set out to locate where the energy of transformer pretraining goes, measured not as raw consumption but as the gap between each component's share of energy and its share of the arithmetic. It defined a diagnostic waste score, a component's energy share minus its compute share, grounded in the roofline model, and computed it for attention, the feedforward sublayer, layer normalization, positional encoding and the token embeddings, with attention split into its projections and its core and the embeddings into the input lookup and the output projection. Compute shares were counted from the published architectures of three Pythia models (160M, 1.4B and 6.9B parameters). Energy shares were measured by profiling each component's forward and backward passes on an NVIDIA T4 GPU, at sequence lengths of 512, 1,024 and 2,048 tokens in FP32 and FP16, eighteen configurations in all, with ten matched passes each; the full set was profiled three times on three different GPUs. Published ablation evidence supplied an ordinal capability ranking, and candidate substitutions for the priority components were measured against the baseline under the same protocol.

The findings are summarized by research question.

1. **Distribution of energy.** Energy did not follow arithmetic. The feedforward sublayer performed 35.0% to 63.3% of the arithmetic and was the largest consumer of energy in 15 of the 18 configurations (17.4% to 70.1%), but used less energy than its compute share in 15. Attention as a whole used 29.2% to 62.7% of the energy. Its projections used less than their compute share in every configuration; its core used more in every configuration, up to 54.8% of all energy at Pythia 160M, 2,048 tokens, FP16, against a compute share of 23.7%. Layer normalization used 0.24% to 2.38% of the energy, 13 to 103 times its compute share; positional encoding 0.40% to 4.25%, 221 to 860 times; and the input embedding lookup 0.005% to 0.20%, 573 to 2,488 times. The output projection stayed close to its compute share. The four memory-bound components (the attention core, layer normalization, positional encoding and the input embedding lookup) each had a positive waste score exceeding its interquartile range across passes in all eighteen configurations, so H1 was supported and H0 rejected for each. The verdict held on dynamic energy, with the unattributed energy redistributed and in both earlier runs; without the passes whose measurement window fell short, it held in the 17 configurations that remained.

2. **Divergence.** The sign of the waste score followed the roofline class in 134 of 144 component and configuration results; all ten exceptions were compute-bound components. The attention core diverged most, from +0.007 to +0.312, ranked first in 15 configurations and second in the other three, and carried a median of 68% of the model's positive divergence; its score rose with sequence length and was higher in FP16. Positional encoding (+0.004 to +0.042) and layer normalization (+0.002 to +0.023) followed. The profile contained two kinds of divergence: the small memory-bound components used 15 to 3,138 times as much energy per operation as the feedforward sublayer but little energy in total, while the attention core used only 1.2 to 5.0 times as much per operation but performed a large and growing share of the arithmetic. The memory-bound scores repeated across runs to within 0.017; the compute-bound scores, notably the feedforward sublayer at Pythia 6.9B FP32, did not.

3. **Priority components and moderators.** Combining the waste score with the capability ranking placed three components in the high-waste, low-capability quadrant: positional encoding (pooled score +0.016), layer normalization (+0.011) and the input embedding lookup (+0.0004), in that order in every configuration. The attention core was the only high-waste, high-capability component. Among the moderators, sequence length moved the waste ranking least, model scale most, and precision mostly by one place; the priority components moved by at most one place under any moderator.

4. **Matched substitutions.** Every priority component received a candidate aimed at its cost mechanism: for positional encoding, the same rotary computation compiled into fused kernels, and its removal; for layer normalization, RMSNorm as separate operators and as one fused kernel; for the input embedding lookup, a factorized embedding through 128 dimensions, applied to the output projection as well. The memory-efficient attention kernel, causal linear attention and grouped-query attention were measured as comparisons. The analytical model predicted the memory traffic of each before measurement.

5. **Energy reduction.** The fused rotary kernel saved 0.29% to 3.10% of the model's energy in every configuration, 56% to 78% of what removing positional encoding entirely would save (0.40% to 4.25%). RMSNorm as separate operators cost 0.48% to 4.50% more than LayerNorm in every configuration, while the fused RMSNorm changed the total by -0.54% to +0.48%. The factorized embedding saved 1.93% to 21.27%, but less than 1% of that came from the input lookup; nearly all of it came from the output side, which is this study's extension and has no established quality cost. The largest savings came from the attention core: the memory-efficient kernel, which computes the same attention, saved 0.79% to 41.54% in every configuration, and linear attention saved up to 45.24% but cost more in two configurations and changes the function. Grouped-query attention saved 2.12% to 12.17% through reduced arithmetic in a component with no positive waste. The analytical model's predicted time ranked the measured effects of all 126 substitution and configuration pairs with a Spearman correlation of 0.92, and the direction of the main effects repeated on the other two GPUs.

### Conclusions

Based on the findings, the following conclusions are drawn.

1. Pretraining energy is not distributed across transformer components in proportion to their arithmetic, and the departure is systematic rather than random: its direction follows each component's position on the roofline. Memory-bound components carry energy shares exceeding their compute shares in every profiled configuration, so the hypothesis is supported, and the roofline's prediction extends from performance to energy for the forward and backward passes of pretraining on this GPU.

2. The diagnostic waste score identifies a different target from raw energy. Raw energy points to the feedforward sublayer, which is the largest consumer in 15 of 18 configurations but an efficient one; the waste score points to the attention core, whose expense is least explained by the arithmetic it performs. Divergence takes two forms that call for different responses: extreme inefficiency per operation in components too small to matter much in total, and moderate inefficiency in a component large enough to dominate the model's waste.

3. The components that combine high waste with low capability are positional encoding, layer normalization and the input embedding lookup, which supports the first proposition. This priority set is stable across model scale, sequence length and precision, so it can be read from any of the profiled configurations. The lookup's membership rests on the thinnest margins in the study and on the convention that places the median capability rank in the lower half.

4. Each priority component has at least one substitution matched to its cost mechanism, and for positional encoding and the attention core the most direct candidates change how a computation is implemented rather than what it computes, while for layer normalization and the embeddings they change the function.

5. Function-preserving substitutions that address a component's cost mechanism directly, the fused rotary kernel and the memory-efficient attention kernel, reduced the model's estimated energy in every configuration, which supports the second proposition for those substitutions. For memory-bound components, changing only the implementation recovered much of the available saving: fusing the same computation into fewer kernels saved energy, and for normalization the implementation mattered more than the algorithm, since replacing LayerNorm with RMSNorm saved almost none while implementing RMSNorm as separate operators cost energy. The priority components yield reliable but bounded savings, limited by their small energy shares; the largest savings lie in the attention core, available without changing the model through a kernel that computes the same attention. The roofline-based analytical model ranked the measured substitution effects with a Spearman correlation of 0.92, which suggests it can screen substitutions before measurement but not replace it.

These conclusions hold for the profiled configurations: Pythia models with random weights, isolated components on one power-capped GPU type where energy closely tracks time, and substitutions evaluated one at a time with estimated rather than whole-model totals.

### Recommendations

In light of the findings and conclusions, the following are recommended.

*For model developers and practitioners*

1. Use fused kernels for the memory-bound components before changing the architecture. A fused rotary kernel and a memory-efficient attention kernel compute the same function within floating-point tolerance, so they carry no quality cost, and saved energy in every profiled configuration.
2. Avoid implementing normalization and positional encoding as chains of separate elementwise operators. Choosing RMSNorm over LayerNorm for energy alone is not supported by these results; its implementation matters more than the algorithm.
3. Prioritize the attention core's implementation when training small models, long sequences or in FP16, where its waste and the measured savings were largest.
4. Do not expect a published inference speed-up to carry over to pretraining energy. Grouped-query attention's reported inference speed-up of more than five times, measured on a T5-XXL checkpoint, corresponded here to a 2% to 12% pretraining energy saving, a different quantity measured on different models.

*For researchers applying the framework*

5. Rank components by the waste score rather than raw energy when deciding where to intervene, and read the score together with the component's total energy share, since a large score per operation can still mean a small saving.
6. Use the roofline-based analytical model to screen candidate substitutions before profiling them, and measure the candidates it ranks highly.
7. Report component energy as shares measured within a single session, and absolute energy only as session-specific, since absolute energy varied between GPUs and the shares of compute-bound components moved as well.

*For future research*

8. Profile the same components on GPUs that are not limited by power and that support newer fused attention kernels, such as FlashAttention-2, to test whether the shares and rankings hold when energy no longer tracks time.
9. Measure components inside a complete training step, with trained weights, to remove the isolation and additivity assumptions and to capture cache reuse and overlap between components.
10. Measure the quality cost of the substitutions that change the function, in particular the output-side factorized embedding, which produced almost all of the factorized embedding's saving and has no published quality estimate, and the removal of positional encoding at Pythia's scale and sequence lengths.
11. Evaluate combinations of substitutions, since the savings measured here were obtained one at a time and should not be added.
12. Replace the ordinal capability ranking with capability measured on the profiled models and configurations, so that waste and capability can be weighed on a common scale rather than by quadrant.
13. Extend the profile to sequence lengths beyond 2,048 tokens and to models beyond 6.9B parameters, where the attention core's share and the role of positional encoding are expected to change.

---

## Trace (Chapter III location of each number)

| Chapter IV statement | Chapter III source |
|---|---|
| Feedforward 35.0-63.3% compute, 17.4-70.1% energy, largest in 15/18, below C2 in 15 | RQ1 Table 5, 1.2 |
| Attention 29.2-62.7%; projections below in every config; core 54.9% vs 23.7% | RQ1 Table 5, 1.1 |
| LN 0.24-2.38%, 13-103x; RoPE 0.40-4.25%, 221-860x; lookup 0.005-0.20%, 573-2,488x | RQ1 1.3-1.5 |
| H1 supported 18/18 for four components; robustness checks | RQ1 Table 6 and following paragraph |
| Sign follows class 134/144; core +0.007 to +0.312, rank 1 in 15, median 68% | RQ2 Direction, Size |
| 15-3,138x per FLOP (LN 15 lowest, lookup 3,138 highest); core 1.2-5.0x | RQ2 Table 7, Two kinds of divergence |
| Memory-bound scores repeat within 0.017 | RQ2 Compute-bound components |
| Priority set and pooled scores; order holds in every config | RQ3 Table 8, Priority components |
| Moderator shifts; priority components at most one place | RQ3 Shifts with the configuration moderators |
| Substitution list | RQ4 Table 9 |
| All savings, 56-78%, <1% from input side, 0.92 correlation, repeatability | RQ5 Table 10, Priority components, Comparisons, Predictions, Repeatability |
| GQA "more than five times" at inference | RQ5 Published results (1.51 s to 0.28 s) |
| Absolute energy varies between GPUs, shares do not | Chapter II Phase 3; methods.md observation 9 |
| Limits in the scope paragraph and recommendations 8-11 | RQ1, RQ2, RQ3, RQ5 limits paragraphs |
