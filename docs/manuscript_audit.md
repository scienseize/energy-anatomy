# Manuscript audit, 2026-11-03

This is a full check of the Google Doc "manuscript alignment", read on 2026-11-03. The Doc was unchanged since Chapter IV was applied, and it had no open comments.

How it was checked:
- Five read-only scans covered: front matter and Chapter I; Chapter II; Chapter III RQ1 to RQ3; Chapter III RQ4 to RQ5 and Chapter IV; references and appendices.
- Every number was recomputed from `data/` with the repo's own analysis code. Cited papers were checked at their primary source.
- Each finding was then rechecked by a separate verifier agent. Only CONFIRMED and PLAUSIBLE findings are listed. PLAUSIBLE means real but your call. Rejected findings are listed at the end.
- "Line" means the line in the Drive Markdown export, not a page number. The quoted text is what to search for in the Doc.

## Status (2026-11-03)

Applied to the Doc after Bill approved: section 2 (abstract); items 3.1-3.9, 3.11, 3.14-3.18 (3.18: the row text only; the Table 1 route is still open), 3.21-3.23, 3.25, 3.26 (Research design sentence only), 3.27-3.29, 3.33-3.39, 3.43, 3.44 (first sentence only), 3.45-3.47, 3.49, 3.50 (the manual TOC; the RQ headings were not added), and 4.1-4.9 and 4.11. The 1.6 appendix boilerplate was also replaced. 3.32's "The waste ordering" fix went in with 3.27. One departure from 4.4: APA 7 needs initials when first authors share a surname, so the citations read "S. He et al., 2024", "H. He et al., 2023" and "B. He & Hofmann, 2024", not "He et al., 2024". All edits were checked against a fresh read of the Doc, and the abstract and TOC pages were checked in the rendered PDF.

Section 5 (repo housekeeping) is committed.

Second pass, also on 2026-11-03, after Bill approved "all the Chapter II re-approvals and judgement calls":
- 3.10, 3.12, 3.13, 3.20, 3.24 and 3.30 applied as proposed. 3.12 and 3.30 were merged into the Phase 3 paragraph.
- 3.19 and 4.10 applied in part. Removed: Shazeer et al. (2017, mixture-of-experts) and Wang et al. (2020). Kept: Shazeer (2019), as the multi-query attention that the grouped-query substitution generalizes (it is cited in Tables 3 and 9); Strubell et al. (2019); and Kaplan et al. (2020), relabelled "for per-component FLOP accounting" because Data analysis cites it for FLOP counting. Added years to Katharopoulos et al. and Lan et al. Wang et al. stays in the references, since it is still cited in the literature review.
- 3.18 closed: Table 1's inference-only exclusion now reads "unless the source is admitted only as method (it defines a technique the study implements)".
- 3.31 applied: a sentence added to the Table 3 note.
- 3.40 applied: "rose 3.8 to 6.8 points above".
- 3.41 applied in Chapter III and Chapter IV: "changing only the implementation recovered much of the available saving without changing the function, and for normalization the implementation mattered more than the algorithm".
- 3.42: no change. Lefaudeux et al. (2022) stays as a method citation; the manuscript does not claim the kernel is derived from it, and Table 3 lists it as "Admitted as method".
- 3.44 (second sentence) and 3.48 applied (Recommendation 1 and RQ5 Priority components).

All 16 edits were checked against a fresh read of the Doc.

Third pass, also on 2026-11-03, with Bill's answers:
- Statement of the Problem: "small-scale cloud GPU profiling" changed to match Chapter II.
- 1.2: the degree reads "BACHELOR OF SCIENCE IN COMPUTER SCIENCE SPECIALIZED IN DATA SCIENCE" on the title page and twice on the approval sheet (the course-program placeholder is filled). The adviser is also the chairperson, which is correct.
- 1.1: the approval date is now a blank line for after the defense. The title date "June 2026" stays for now, by Bill's choice.
- Authors: Bill Ian Alcantara is added as second author on the title page, the approval sheet and the consent form.
- 1.5: the consent form has both names, the third author line is removed, and the release option is "Available to library patrons immediately". Signatures and date stay blank, for signing.
- 1.4: the AI-usage statement is written (Claude through Claude Code, for code, drafting and revision, and checks; no data generated). The conflict of interest reads "no conflict" with the alternative removed. The Acknowledgement stays a placeholder for Bill.
- 1.6: Appendices A to C have headings with placeholder notes, and the appendix intro is updated with its highlight removed.
- 1.7: Bill confirms Figures 1 to 3 are current.
- 1.8: the TOC note stays as a reminder; a real TOC must be inserted in Google Docs (Insert > Table of contents), which the API cannot do.

Still open, Bill's to do: the Acknowledgement text, the title-page date, the Appendix A to C documents, signatures and dates, and inserting the real TOC.

## 1. Blockers: author-only items (cannot be fixed from the repo)

| # | Where | Problem | Needed |
|---|---|---|---|
| 1.1 | Title page, approval sheet | Title date "June 2026" and "passed on July 4, 2026" come before the October runs, and the NVIDIA reference was "Retrieved October 17, 2026" | Actual submission and approval dates |
| 1.2 | Title page vs approval sheet | Degree is "BACHELOR OF SCIENCE IN COMPUTER SCIENCE" on one page and "BACHELORS IN SCIENCE MAJOR IN COMPUTER SCIENCE SPECIALIZED IN DATA SCIENCE" on the other | Official degree wording. Also confirm that the adviser may also be chairperson (the same name appears for both). |
| 1.3 | Approval sheet | "[insert the students course program in all capital letters]" | Fill |
| 1.4 | Declarations | Acknowledgement is still the template instruction; AI usage says "[brief description]"; conflict of interest keeps the "[Or: ...]" alternative | Write the acknowledgement and the AI-usage statement; delete the alternative |
| 1.5 | Consent form | No release option ticked; names, signatures and date blank | Fill, or confirm they are completed on paper |
| 1.6 | Appendices | A (Turnitin), B (letters) and C (panel recommendations) are listed in the TOC but absent. Template boilerplate sits above Appendix D ("This section contains a set of crucial materials such as data gathering tools...") | Attach A to C, or remove them from the TOC. Replace the boilerplate with "This appendix gives the full versions of Tables 4, 5 and 7." |
| 1.7 | Figures 1 to 3 | No source file in the repo (data/figures has only Figures 4 to 9). The export shows an image at each caption, but the content cannot be checked from text | Check in the Doc that they are the current versions |
| 1.8 | TOC | Bracket note "[In Google Docs, replace this list with Insert > Table of contents ...]" | Insert the real TOC and delete the note |

## 2. Abstract (blocker; replacement ready)

The current abstract is written as a plan ("are being analyzed", "will be compared"), still claims "published ... benchmark evidence" for energy, and is 237 words (minimum 250). Use `docs/abstract_revision.md` with two verified corrections:
- "the feedforward sublayer, the largest consumer of energy, used less than its compute share in most configurations" becomes "the feedforward sublayer, the largest consumer of energy in 15 of 18 configurations, used less than its compute share in 15".
- "The roofline-based analytical model ranked" becomes "The roofline-predicted time ranked" (0.92 is for predicted time; predicted traffic alone gives 0.68).

The result is 346 words. Delete the "[Abstract is 237 words ...]" note.

## 3. Factual errors in the text (should fix; verified, exact wording proposed)

### Chapter I
| # | Location | Current | Fix | Evidence |
|---|---|---|---|---|
| 3.1 | Lit review, ML energy measurement | "roofline modeling has been applied to linear-attention and related kernels to expose their energy limits (Beck et al., 2025)" | "...to expose their runtime and arithmetic-intensity limits (Beck et al., 2025)" | arXiv 2503.14376 is about linear-RNN/xLSTM kernels; it measures speed and arithmetic intensity, not energy |
| 3.2 | Theoretical framework | "a prediction Beck et al. (2025) confirm empirically for transformer kernels" | "a prediction consistent with roofline analyses of fused linear-RNN kernels (Beck et al., 2025), which measure runtime and arithmetic intensity rather than energy" | same |
| 3.3 | Lit review; conceptual framework; Ch III RQ1 Discussion | Jain et al. (2025) "attributes raw energy rather than treating the divergence between measured energy and useful arithmetic as the signal of waste"; "attributes it in raw terms"; "attributed raw energy" | Lit review: "...and it reports energy per FLOP by component without a roofline account of why components diverge or a capability weighting for which to target". Framework: "which measures inference energy per component and per FLOP". Ch III: "report raw component energy and energy per FLOP during inference" | CLEAR abstract: "FLOPs alone fail to capture true component-level energy cost"; it reports that attention has higher energy per FLOP. **This affects the novelty claim:** claim the roofline classification and the capability overlay, not the divergence idea itself |
| 3.4 | Conceptual framework, C4 | "the scores across all components sum to zero" | "the scores across all components sum to minus the unattributed energy, which is small (Table 5), so they are close to zero-sum" | DESIGN.md; Ch III RQ2 |
| 3.5 | Conceptual framework, C5 | "sequence length inflates attention's data movement faster than its useful arithmetic" | "sequence length grows attention's arithmetic in proportion, and its data movement nearly as fast (1.8 to 1.9 times per doubling)" | Ch III RQ1 and RQ2 say the reverse of the current text |
| 3.6 | Lit review, sustainability | "making these works admissible evidence under the screening criteria of Chapter II" | "so they are retained as context only under the screening criteria of Chapter II, not as attribution evidence" | Table 1 excludes whole-model aggregates; nothing is compared with whole-run totals |
| 3.7 | Background (twice), lit review; Ch III RQ1 1.2 and Discussion | Feedforward does "most of the" computation/arithmetic | "the largest share of" | Its compute share is 35.0% to 63.3% |
| 3.8 | Background; theoretical framework | "Attention is the clearest case, memory-bound"; "attention is memory-bound" | "The attention core is the clearest case: memory-bound..."; "the attention core is memory-bound" | Table 5: attention as a whole is mixed; its projections are compute-bound |
| 3.9 | Conceptual framework (C2 and two other places) | "FLOP share" | "compute share", as in every table | Terminology |

### Chapter II
Items marked (approved) change wording you approved on 2026-10-17 (chapter2_revisions.md), so each needs your re-approval.

| # | Location | Problem | Fix |
|---|---|---|---|
| 3.10 | Research design; Population (approved R2/R3) | "fit the rented GPU", "rented GPU instances". It was Kaggle's free T4, and a full 6.9B FP32 model (27.4 GB of weights) cannot fit in 16 GB; only the isolated units do | "Each configuration is profiled through its separately measured units, which fit the free Kaggle T4, an NVIDIA GPU with 16 GB of memory (NVIDIA, n.d.); model energy is composed from them." Also replace "rented" in the other two places |
| 3.11 | Data analysis, decision rule | "because the scores sum to zero across components and some component will always be positive" | "because the component scores sum to minus the unattributed energy share, so a score is meaningful only relative to the rest of the model" |
| 3.12 | Phase 3 (approved R7) | "absolute energy differs between sessions on different physical GPUs while energy shares do not" | "...while the tested components' scores repeat to within 0.02 across the three runs, and the near-zero scores of the feedforward sublayer and output projection can change sign" |
| 3.13 | Phase 3 (approved R7) | "instrumentation samples power at millisecond resolution", which the repo does not support | "Because the GPU's energy counter updates far more slowly than a single component kernel runs, while layer normalization executes in microseconds" |
| 3.14 | Research design | "rather than by training a model and recording its energy use directly". Energy is recorded directly | "by profiling the energy of isolated transformer components on fixed configurations, comparing the results with published data and derived analytical quantities, without training any model" |
| 3.15 | Phase 5/6 | The output-side factorization (nearly all of that substitution's saving) is never disclosed as this study's extension | Add: "The output-side factorization is this study's extension of ALBERT's input-side factorization, so no published evidence covers it and its quality cost is unmeasured." |
| 3.16 | Table 3, Zhu et al. row | "LLaMA pretrained without normalization layers" | "LLaMA pretrained with DyT in place of normalization layers" |
| 3.17 | Table 3 note | "one of them as a preprint (He, Sun, et al., 2024)" | "four of them as arXiv preprints (He et al., 2024; Rabe & Staats, 2021; Shazeer, 2019; Hsu et al., 2024)" |
| 3.18 | Table 3, Shazeer (2019) row | "Origin of grouped-query attention (multi-query attention)". GQA is Ainslie et al. (2023). The row is also "Admitted as method" with "Inference only", which Table 1 has no route for | "Origin of multi-query attention", and either add a method-only route to Table 1 or mark the row "Excluded (superseded by Ainslie et al., 2023)" |
| 3.19 | Population, seminal exceptions (approved R4) | Lists Shazeer et al. (2017, MoE), Shazeer (2019), Wang et al. (2020, Linformer) and Kaplan et al. (2020) under the rule "a construct or method the study directly uses"; none is used. "Katharopoulos et al." and "Wang et al." lack years | Keep Katharopoulos et al. (2020) and Lan et al. (2020) and remove the rest, or add screening rows for them. Decide whether Strubell et al. (2019) passes the rule |
| 3.20 | Phase 3 (approved R7) | No protocol numbers, though Ch III relies on "ten matched passes" | Add: "Each unit receives 20 warm-up iterations, a calibrated repetition count giving windows of at least 2 s, and ten measured passes, with rotating input buffers larger than the L2 cache, a 10 s idle window every 30 minutes, and a thermal warm-up at session start." |
| 3.21 | Population; Phase 2 | FP16 not defined as pure half precision; the baseline attention core is not said to be eager and unfused (Ch III relies on this) | Add "with parameters, activations, softmax and loss all in half precision and no mixed-precision autocast"; and after the attention-core description, "as eager operators that write the full score matrix to memory" |
| 3.22 | Data analysis | "the ridge point of the profiled GPU" (one number); FLOPs said to come "directly from the architecture's published dimensions" | "falls below the ridge point of the profiled GPU for that unit's precision and peak (about 25 FLOP per byte in FP32; 203 for FP16 matrix multiplication and 51 for FP16 elementwise operations, the FP16 elementwise peak being an assumption)". Say that FLOPs and bytes are traced from the operators the code runs |
| 3.23 | Phase 2 | The loss is omitted, and the model total is never defined | Add: "The cross-entropy loss is measured as its own component. The model total is L times the transformer block, plus the input lookup, the final layer normalization, the output projection and the loss; the 2L + 1 layer normalizations are pooled into one component." |
| 3.24 | Research design; Phase 3 (approved R7) | "small scale", "small-scale cloud GPU profiling". Units are at full model dimensions | "built at full model dimensions and run on a free Kaggle T4"; "by profiling isolated components at full model dimensions on a cloud GPU" |
| 3.25 | Research design | Comparative stage covers only "the priority components" | "for the priority components first, with candidates for the other components reported as comparisons" |
| 3.26 | Research design vs Phase 6 vs data analysis | Published results are "compared", "qualitative" and "checked" in three places | Research design: "which the measured savings are set beside qualitatively", to match Phase 6 and Ch III ("not directly comparable") |
| 3.27 | Data analysis | Ch III analyses never described: the dynamic-energy check, renormalized shares, dropping short-window passes, three-run repeatability, the pooled median and quadrant rule, paired one-moderator rank shifts ("cross-tabulating" says otherwise), the Spearman prediction test | One sentence each in Data analysis |
| 3.28 | Data analysis | "All quantities are expressed as shares". Ch III also reports energy per FLOP, ratios, IQR and Spearman | "Shares are the main quantities...; energy per floating-point operation ... is reported alongside them to guard against components with very small compute shares." |
| 3.29 | Ch III limitations | Ch II excludes schedule-level energy (Chung et al., 2024); Ch III limitations never mention it | Add one sentence to the RQ1 limits paragraph |
| 3.30 | Phase 3 (approved R7), PLAUSIBLE | "the full set of configurations is profiled three times" and "The profiling protocol is fixed in advance". The substitution set grew between runs (15, 16, 17 units), and the analysis choices were fixed on 2026-10-17, after runs 1 and 2 | "The measurement protocol and the decision rule were fixed before the first full run; the eight baseline components were identical in the three runs, and the substitution set grew between them." |
| 3.31 | Table 3 / note, PLAUSIBLE | Measurement and attribution sources (You 2023, Jain 2025, Chung 2024/2025, Dao 2022/2024, Biderman 2023) are not screened | Add to the note: Table 3 covers capability and technique evidence only; the rest are cited as method and background |
| 3.32 | Data analysis, PLAUSIBLE | Moderator analysis cites Kaplan, Hoffmann and Peng (FP8-LM fits precision only); "This ordering is then recomputed" reads as the capability ordering | Cite Peng for precision only; "The waste ordering is then recomputed across the full configuration grid" |

### Chapter III
| # | Location | Problem | Fix |
|---|---|---|---|
| 3.33 | Table 5, RQ1 1.1, Ch IV Summary 1 | "54.9%" for the attention core peak; the repo value is 54.846 | "54.8%" in all three places |
| 3.34 | Table 8, rank 2 cell | The printed cells compare 48 attention layers on 70B (-7.0) with 8 MLP layers on 13B (-6.3), so they appear to rank attention above feedforward. Like-for-like, MLP removal costs more in every model | "Dropping 20 attention layers: Llama-2-13B average 68.2 to 64.9; the whole attention sublayer is removed (He et al., 2024)" |
| 3.35 | RQ1, robustness paragraph | Says the verdict stayed "18 of 18" when the 24 short-window passes were dropped. Dropping their 16 matched sets removes Pythia 160M/512/FP16 entirely, so the check runs on 17 configurations | Move the dynamic-energy, renormalized and earlier-run checks into one sentence ending "and in both earlier runs on different GPUs", then: "When the 16 matched sets containing the 24 passes whose measurement window fell short of the 2-second target (1.5 to 2.0 seconds) were dropped, it was 17 of 17, because Pythia 160M at 512 tokens in FP16 then has no usable passes." Fix methods.md:392 to match |
| 3.36 | Table 4 note | "each side sums to 100%"; the medians on the measured side sum to 99.65% to 100.09% | "...renormalized within each pass, so each pass's shares sum to 100%; the medians shown on the measured side sum to between 99.65% and 100.09%." |
| 3.37 | RQ1 hypothesis test vs RQ2 direction | "five" names two different sets (the five components; the five memory-bound units including the loss) | "Four of the components under test are memory-bound..." and "...is not one of the four components under test" |
| 3.38 | RQ5, fused RMSNorm | "saved in 14 configurations and cost more in 3" leaves out the 18th | Add: "The remaining configuration, Pythia 1.4B at 1,024 tokens in FP32, fell within its interquartile range." |
| 3.39 | RQ5 prediction test, minor | "all 126 substitution and configuration pairs" does not say the removal is excluded | Add "(the removal of positional encoding, which runs nothing, excluded)" |
| 3.40 | RQ1 1.2, PLAUSIBLE | Feedforward "rose slightly above" its compute share at 6.9B FP32, which is 3.8 to 6.8 points | Your call; neutral wording: "rose 3.8 to 6.8 points above" |
| 3.41 | RQ5 Discussion and Ch IV Conclusion 5, PLAUSIBLE | "implementation matters more than algorithm for the memory-bound components" generalizes from normalization. Removing positional encoding saved more than fusing it in 18 of 18 configurations, and linear attention saved more than the memory-efficient kernel in 10 of 18 | Scope it to normalization in both places, or keep it with a caveat |
| 3.42 | Table 9 source column, PLAUSIBLE | Lefaudeux et al. (2022) reads as the origin of the kernel; the repo notes that no source states the derivation | Keep it as a method citation, or name the PyTorch memory-efficient SDPA backend |

### Chapter IV (my draft; overstatements against Chapter III)
| # | Location | Fix |
|---|---|---|
| 3.43 | Conclusion 4 | "for the memory-bound components the most direct candidates change how a computation is implemented" becomes "for positional encoding and the attention core the most direct candidates change how a computation is implemented rather than what it computes, while for layer normalization and the embeddings they change the function" |
| 3.44 | Conclusion 5 | "Substitutions that address a component's cost mechanism directly reduce the model's estimated energy" becomes "Function-preserving substitutions that address a component's cost mechanism directly, the fused rotary kernel and the memory-efficient attention kernel, reduced the model's estimated energy in every configuration" (linear attention cost more in two configurations; separate-operator RMSNorm in all 18). PLAUSIBLE: "ranks substitutions accurately enough to screen them" becomes "ranked the measured substitution effects with a Spearman correlation of 0.92, which suggests it can screen substitutions before measurement but not replace it" |
| 3.45 | Conclusion 2 | "which is the largest consumer but an efficient one" becomes "which is the largest consumer in 15 of 18 configurations but an efficient one" |
| 3.46 | Recommendation 4 | It sets the 5x inference figure beside the 2% to 12% saving, which Ch III says are not comparable. Replace with "Do not expect a published inference speed-up to carry over to pretraining energy. Grouped-query attention's reported inference speed-up of more than five times, measured on a T5-XXL checkpoint, corresponded here to a 2% to 12% pretraining energy saving, a different quantity measured on different models." |
| 3.47 | Recommendation 7 | "absolute energy varied between GPUs while shares did not" becomes "absolute energy varied between GPUs and the shares of compute-bound components moved as well" |
| 3.48 | Recommendation 1, Summary 5, PLAUSIBLE | "carry no quality cost" becomes "compute the same function within floating-point tolerance, so they carry no quality cost" |

### Front-matter lists
| # | Problem | Fix |
|---|---|---|
| 3.49 | List of Figures has Figure 9 before Figure 8 | Swap |
| 3.50 | TOC has "Theoretical/Conceptual Framework" (the body has two headings) and no "Hypothesis"; the RQ headings are missing (PLAUSIBLE, depth choice) | Two sub-entries plus "Hypothesis"; RQ headings are your call. Inserting a real TOC (1.8) fixes all of this |

## 4. References (should fix; checked at primary sources)

| # | Entry | Fix |
|---|---|---|
| 4.1 | EnergAt: "He, S., et al. (2023)" | "He, H., Friedman, M., & Rekatsinas, T. (2023). EnergAt: Fine-grained energy attribution for multi-tenancy. In Proceedings of the 2nd Workshop on Sustainable Computer Systems (HotCarbon '23). https://doi.org/10.1145/3604930.3605716" (check the diacritic: Hè) |
| 4.2 | "et al." inside six author lists (APA 7 lists up to 20 authors) | Beck (4 authors: Beck, Pöppel, Lippe, Hochreiter); Krajewski (12, all); Peng H. FP8-LM (20, all); Du GLaM (27), Jiang Mixtral (26) and Peng B. RWKV (32) take the first 19, an ellipsis, then the last author. Full corrected entries are in the verifier output, summarized below this table |
| 4.3 | In-text "Peng, B., et al., 2023" and "Peng, H., et al., 2023" | "B. Peng et al., 2023"; "H. Peng et al., 2023" |
| 4.4 | In-text "He, Sun, et al., 2024" (five places) | "He et al., 2024" (no other He 2024 et al. entry collides) |
| 4.5 | First citation "(U.S. EPA, 2023)" | "(U.S. Environmental Protection Agency [EPA], 2023)" |
| 4.6 | Dao entries out of order | Dao (2024); Dao, Fu, ... (2022); Dao & Gu (2024) |
| 4.7 | Strubell 2019: no DOI, no pages | "(pp. 3645–3650). Association for Computational Linguistics. https://doi.org/10.18653/v1/P19-1355" |
| 4.8 | Hyphen page ranges in Katharopoulos, Luccioni 2023, Strubell, Williams | En dashes |
| 4.9 | Sevilla et al. (2022) cited as "prior energy-measurement work" (a compute-trends paper) | Cite You et al. (2023) alone and delete the Sevilla reference (it is cited nowhere else) |
| 4.10 | Wang et al. (2020) named as a seminal exception with no screening record | See 3.19 |
| 4.11 | NVIDIA "Retrieved October 17, 2026" | Drop the retrieval date (APA allows this for a stable page), or use the real access date (see 1.1) |

Corrected author lists for 4.2 (primary sources: arXiv and the ACL Anthology):
- Du et al. 2022: Du, N., Huang, Y., Dai, A. M., Tong, S., Lepikhin, D., Xu, Y., Krikun, M., Zhou, Y., Yu, A. W., Firat, O., Zoph, B., Fedus, L., Bosma, M., Zhou, Z., Wang, T., Wang, Y. E., Webster, K., Pellat, M., Robinson, K., . . . Cui, C.
- Jiang et al. 2024: Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., Chaplot, D. S., de las Casas, D., Bou Hanna, E., Bressand, F., Lengyel, G., Bour, G., Lample, G., Renard Lavaud, L., Saulnier, L., Lachaux, M.-A., Stock, P., Subramanian, S., Yang, S., . . . El Sayed, W.
- Krajewski et al. 2024: Krajewski, J., Ludziejewski, J., Adamczewski, K., Pióro, M., Krutul, M., Antoniak, S., Ciebiera, K., Król, K., Odrzygóźdź, T., Sankowski, P., Cygan, M., & Jaszczur, S.
- B. Peng et al. 2023: Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., Cao, H., Cheng, X., Chung, M., Derczynski, L., Du, X., Grella, M., GV, K. K., He, X., Hou, H., Kazienko, P., Kocoń, J., Kong, J., Koptyra, B., . . . Zhu, R.-J. (check the diacritics against the PDF)
- H. Peng et al. 2023: Peng, H., Wu, K., Wei, Y., Zhao, G., Yang, Y., Liu, Z., Xiong, Y., Yang, Z., Ni, B., Hu, J., Li, R., Zhang, M., Li, C., Ning, J., Wang, R., Zhang, Z., Liu, S., Chau, J., Hu, H., & Cheng, P.

## 5. Repo housekeeping (not in the manuscript)

- docs/methods.md:392 describes the short-window check wrongly (see 3.35): it should say the check "removes Pythia 160M at 512 tokens in FP16 entirely" and give a bound of 0.007, not 0.005.
- The RQ5 input-only factorized figure (-0.01% to +0.11%) is in no committed output, and the chapter3_rq5_draft.md trace points to code that does not produce it. Add it to data/derived/substitutions.csv and fix the trace.
- The comment at src/anatomy/analysis.py:444 says "negative in 8 configs"; in run 3 it is 5.
- data/manual/sources.csv rows S01, S05, S06, S13, S14 and S18 say "Not yet in the manuscript References"; all six are there now.

## 6. Rejected by the verifiers (no action)

- The "[image]" markers at the figure captions: this is how the export shows embedded images.
- H0/H1 lacking the decision-rule conditions: the hypotheses are directional and the rule operationalizes them.
- The List of Tables leaving out the "(full table ...)" parentheticals.
- The dashboard as "the final phase of data gathering": consistent with Phase 7.
- Table 2 "does not list the eighteen configurations": they are in its note.
- Table 3 lacking verifiability, sequence-length and precision columns.
- GQA "0.64 times the energy": the median is 0.645, which rounds to 0.64.
- "in every configuration" lacking the IQR condition: Table 6 shows both conditions hold in 18 of 18.
- "8 x 18 = 144 pairs": the premise is wrong; 126 = 7 profiled substitutions x 18.
