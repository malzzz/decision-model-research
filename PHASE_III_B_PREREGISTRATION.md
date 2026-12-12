# Phase III-B preregistration • computational dependency and schema facilitation

This specification, the [analysis sources](phase3b/), the [selected requests](phase3b/manifest/) and the [configuration](phase3b/config.json) are to be committed together before the first confirmatory inference. Base corpus v1.0.0 at `ade4eede0c028b21368e074ebd8fb082546f3e01`. No training. The development observations have informed pipeline design and precision planning. Only the two held-out partitions enter confirmatory inference.

## Estimand and decision rule

For observation i and position p (anchor first or last), compute L = −ln(max(10⁻¹², probability of the correct anchor letter)). Compute the mean of the two differences L(S5.common) − L(S1.common) *within* i. Average those 720 values equally. Thus the combined estimate weights new instances 2/3 and new structures 1/3. A positive number favors the immediate prerequisite. Average losses, never probabilities. Keep the two positions separately in secondary tables. Estimate the corresponding gain L(S0) − L(S1.common) on the same observations, using the same solo loss in both positional comparisons. S5.common versus S0 uses the same convention.

The **one primary inference** is the two-sided 95% hierarchical percentile interval for the combined order-averaged S5 minus S1 NLL gain, testing zero. A lower limit above zero supports a positive relative effect, an upper limit below zero supports a negative effect. Apply the following practical thresholds to the full interval, not just the point estimate.

* Adopt **±0.020 nats per observation** as a symmetric region of practical equivalence for a mean gain. It represents approximately a 2% change in geometric mean true-class probability. This is a research choice, not a deployment requirement. Require the whole interval inside the region for equivalence. Require the whole interval above +0.020 or below −0.020 for a resolved practically meaningful advantage or disadvantage. A statistically directional effect can still be small.
* A confidence interval spanning zero and extending outside the region is inconclusive for equivalence. State whether it excludes a benefit of +0.020. A null average cannot establish per-example invariance. For context, also flag point changes of 2 accuracy points or 0.010 multiclass Brier units. These cannot replace the primary decision.
* Require positive evidence on **both** the primary contrast and the multiplicity-adjusted S1 versus solo contrast to call a common-length gain consistent with genuine facilitation. If S1 beats S5 but is practically equivalent to solo, consider recovery from interference. If the solo interval is unresolved, leave facilitation unresolved. If S1 and S5 are equivalent and both beat solo, describe a generic joint benefit. If both lose to solo, report generic interference. Claim no useful average difference at this scale only when the relevant intervals establish equivalence.
* H0 permits large movements with no directional gain. H1 is consistent with a benefit over independent or unrelated questions shared with the sibling. To distinguish H2 from H1, look for an additional adjusted S1 advantage over S4. Report whether native S1 versus S5 has the same sign and adjusted support. A discrepancy limits transfer to other formulations. For H3 require further structure-specific evidence, including adjusted distance or ordering contrasts and coherent sensitivity diagnostics. A difference from S5 alone cannot establish H3. Restrict claims of transfer to unseen structures to the separately reported new-structures results, with pointwise uncertainty. Do not infer internal pathways.

## Population, selection and allocation

All 480 new-instance and 240 new-structure primaries receive solo plus both positions of common S1 and S5. All 480 development primaries have that same core. All 1,200 receive both native S1/S5 positions and the corresponding S9 controls. Negative controls, warmups, sentinels, capacity checks and observation-free inputs are excluded from ordinary scores. The [selection code](phase3b/selection.py) and [block design](phase3b/design.py) operate only on frozen inputs and structural metadata. An execution-order shuffle is seeded by block name. Two independent clients take alternating indices, one per GPU pair. No prompt splitting, cross-request batching or context reduction.

The measured pilot planning model implies about 4.7 active service hours for the selected blocks, before model loads. The long graph interventions would otherwise dominate. Select the lowest SHA-256 values of UTF-8 `B2-rank-16/` concatenated with the observation ID within each split and generator. Take 2 development, 4 new-instance and 8 new-structure primaries per design, respectively. That yields 96, 192 and 96, preserving the held-out mix. The graph sample covers every generator. For B2 use this sample even when extra S2/S4 results exist from the twin experiment. Do not infer a distant effect for observations with no distant parent. Do not infer an order effect when intermediates have no precedence. The two held-out strata respectively contain 136 and 76 S2-eligible records, 142 and 84 S6/S7-eligible records.

| Block | Planned unique HTTP tests | Role |
|---|---:|---|
| pilot | 277 | 36 development primaries, including diagnostic ablations, one alias reused |
| dev | 2,220 | remaining 444 development cores |
| core | 3,600 | complete confirmatory core |
| native | 9,306 | two orders of S1, S5 and their exact S9 controls |
| graph | 7,942 | common and native S2, S4 and S8, native S3, S6 and S7 plus matched S9, when applicable |
| twins | 2,592 | edits and missing source cells for S0 and common S1, S2, S4, S5 |
| naming | 1,000 | all 200 renamed observations under S0 and common S1 and S5 |

Deduplicate by SHA-256 of the exact compact UTF-8 SystemOne body without sorting keys. Keep every alias and resolve it to the tested response, never to a warmup. The six shared qualification probes are repeated separately on both replicas and the four-device server. Inputs are generated through the frozen adapter. Diagnostic versions additionally replace only the state. The overlong test is supposed to fail. Apart from these tests, all processed inputs must retain their complete token counts and fingerprints.

## Inference and multiplicity

Keep schema pairs and both positions together. For a fixed-design descriptive interval, draw whole observations with replacement within each family and split, preserving stratum sizes. For the primary design-aware interval, first resample generators within each family and split, then draw whole observations independently for each occurrence of a selected generator, matching its eligible count. Preserve the original family-by-split weight after each draw. Use 12,000 draws with the deterministic seed rule in [effects.py](phase3b/effects.py) and its [methods](phase3b/methods_effects.md). Use percentile quantiles. Neither resampling scheme compensates for systematic similarities among generators or the shared design backbone. There are only two held-out designs in each family. Hierarchical intervals may be unstable or conservative and should not be interpreted as exact coverage.

One family of twelve secondary tests uses two-sided **99.5833%** hierarchical percentile intervals (Bonferroni, α = 0.05/12) on combined, order-averaged NLL gains. Positive favors the left condition below. Apply the same practical bounds using the adjusted intervals for these claims.

1. Common S1 versus solo.
2. Common S5 versus solo.
3. Native S1 versus native S5.
4. Native S1 versus its S9.
5. Native S5 versus its S9.
6. Common S1 versus common S4.
7. Common S1 versus common S2.
8. Common S2 versus common S5.
9. S3 versus solo.
10. S6 versus S7.
11. Common S8 versus solo.
12. S3 versus its S9.

Every other contrast, subgroup, split-specific interval, McNemar test, transition, calibration estimate and sensitivity check is descriptive or exploratory. Report both partitions separately, both orders, last minus first, generator and family effects, omissions of each generator and family, and effects excluding the largest 1, 5 and 5% by absolute paired NLL movement. No tail exclusions enter the primary decision. Give absolute gains and gains divided by comparator mean loss. Report variation with depth, number of direct prerequisites and intermediate nodes, any multi-parent computation, farthest shortest ancestor distance, level, noise and state length. Level is generator specific. Summaries by family and level guard against overinterpreting pooled levels.

Use all four probabilities, alphabetically first maximum on ties, Brier summed over four one-hot components, equal-mixture Jensen–Shannon divergence in nats, ten equal-width left-closed ECE bins including one in the last bin, complete ties in risk–coverage curves, and high confidence at maximum probability ≥0.90. Count clipped gold probabilities and report 10⁻⁸ and 10⁻¹⁵ floor sensitivities regardless of clipping. Use exact two-sided paired discordance tests for accuracy at a fixed position only. Count wrong-to-wrong winner changes separately.

## Additional checks fixed with this plan

* [B3–B5 methods](phase3b/methods_extensions.md) govern twin and naming clusters, direction of updating, invariant-field changes, interactions and generator-adjusted auxiliary associations. Both members and both positions stay together. These are selected interventions. Associations with auxiliary correctness do not identify a mediator.
* [BF16 methods](phase3b/methods_bf.md) and the [random manifest](phase3b/manifest/bf_random.json) govern a stratified random sample of two per family per confirmatory split, plus up to two per split in each of five disjoint categories, selected sequentially after core completion. These are ≥90% winner changes, improvements, regressions, stable observations and long core prompts. Evaluate all five core conditions, keeping random and targeted summaries distinct. BF16 is numerical verification on the same observations. It changes both backend and precision.
* Compare to uniform four-way guessing and to the most frequent semantic meaning per generator from its ten development rows, lexical tie break. Map meanings back to the current options. Report hard decisions and add-one-smoothed class frequencies for probability loss. Use uniform expected scores on unseen designs. Compare the 36 development solos with the same options after retaining only the rule paragraph, and after replacing all state with a constant omission marker. Treat these as distribution shifts.

## Failures and stopping

No selection on correctness, predictions or preliminary confirmatory effects. All four GPUs use the same Q8 mixed checkpoint and bounded traced server. Require a single head call, exact full and state fingerprints, matching spans, finite probabilities in [0,1] with absolute sum error below 10⁻⁵, and complete letter sets. A repeat deviation above 10⁻⁵ triggers investigation. Every hundred requests per client, repeat the block's shortest input. Record each block and attempt separately. Stop on an audit failure, resource exhaustion or worker fault. Preserve the failure, diagnose operational causes and rerun only missing or invalid jobs with the frozen projection and configuration. An incomplete primary block cannot yield a complete confirmatory claim. A permanent resource failure in a secondary block must be documented with affected comparisons and denominators. Never replace a difficult example. Any material change to the analysis after locking must be disclosed and separated from these decisions.

## Development evidence available at lock

The [480-case development estimate](phase3b/preflight/development/effects_contrasts.csv) was +0.01536 nats (paired SD 0.31944) with a hierarchical interval of −0.02642 to +0.05970. S1 and S5 both reduced loss from solo on average by 0.07557 and 0.06021 respectively. The 36 pilot cases are included exactly once. No primary gold probabilities required clipping. Use the preselected 0.90 confidence threshold despite poor development calibration, as a diagnostic rather than a deployment rule.

The [planning approximation](phase3b/preflight/development/effects_precision.json) estimates within-design variance 0.09336 and between-design variance 0.00798 from development. Assuming exchangeability across designs, the estimated 95% half-widths are 0.0372 nats for new instances, 0.0636 for new structures and 0.0326 for the combined test. Estimated combined power is 22% for 0.020 nats and 85% for 0.050, with an 80%-power detectable effect of 0.0467 nats. This normal approximation is a planning aid, not an estimate of achieved bootstrap coverage. It suggests low precision for an equivalence claim. Retain the fixed practical margin and complete every planned primary request without examining interim effect estimates or changing allocation.
