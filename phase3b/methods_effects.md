# B1 and B2 analysis specification

[Analysis code](effects.py) · [Plot code](plots_effects.py) · [Synthetic tests](tests_effects.py)

## Analysis sets

The primary sample pools the two confirmatory partitions, weighting observations equally. It contains 480 new instances of 48 designs represented in development and 240 observations from 12 unseen designs. These two estimates are also reported separately. Development contains another 480 observations and never enters a confirmatory estimate. The pooled row shares its observations with the partition rows.

Use only original primary observations in B1 and B2. The response audit assigns canonical IDs, joins keys and restores condition aliases for identical request bodies. Each named condition contributes at most one result in a given order for a given observation. Reusing a response in multiple contrasts does not add observations. Never use a selected twin, renaming, repeat, negative control or missing-evidence trial as an additional primary observation.

B1 uses all primaries. B2 uses the hash-ranked sample specified by [the selection code](design.py), with two development, four new-instance and eight new-structure observations per represented design. This gives 96, 192 and 96 respectively before restricting individual contrasts to eligible graphs. A pilot alias or a response requested to complete a twin cannot expand this sample. S2 requires a node at shortest-path distance of at least two edges. S6 and S7 require an ordered pair of intermediates. Both orders are required for every inferred joint contrast. Final coverage checks reject absent planned cells. A structurally inapplicable comparison contributes no observation to that contrast.

## Estimand and sign

A contrast name lists the test first and its reference second. A trailing **c** denotes a common-length variant. For losses the improvement is the reference loss minus the test loss. For accuracy and correct-answer probability it is the test value minus the reference value. Thus a positive difference favors the first named condition. Relative reductions in NLL and Brier loss are the mean improvement divided by the mean reference loss, given a positive denominator.

Take natural logarithms and use NLL = −log(max(1e−12, p of the correct answer)). Report zero and below-floor counts. Recompute each NLL difference with floors of 1e−8 and 1e−15. The Brier score sums the four squared deviations from the one-hot key without division by four. The first maximum in alphabetical letter order breaks a tie. Use the same anchor meaning mapping across schemas.

For an observation i the primary effect is

```text
d(i) = 0.5 × [
    NLL(S5.common.first) − NLL(S1.common.first)
  + NLL(S5.common.last)  − NLL(S1.common.last)
]
```

Compute each loss on its original probabilities before averaging over order. The solo score is the same reference for either order. The two-order difference against solo therefore subtracts the mean joint loss from the single solo loss. The position interaction subtracts the anchor-first gain from the anchor-last gain, paired within the observation. Positive interactions indicate a larger gain with the anchor last.

## Inference

The single primary comparison is the mean d(i) across 720 confirmatory observations. Use the two-sided 95% hierarchical percentile interval. The practical band is ±0.02 nat, around a 2% change in the geometric mean probability assigned to the correct answer. The entire interval must fit inside the band to support practical equivalence at that scale. A directional effect can also be small in practice. Improvement relative to an independent task requires a separate comparison to solo before claiming facilitation.

The following twelve **order-averaged confirmatory NLL differences** form one secondary family. Use two-sided Bonferroni-adjusted hierarchical intervals at 1 − 0.05/12 for each, retaining all twelve slots regardless of eligibility. These bounds appear as `bonf_lo` and `bonf_hi` in [the contrasts table](derived/effects_contrasts.csv).

| Contrast ID | Test | Reference |
|---|---|---|
| S1c-S0 | Immediate prerequisite | Solo |
| S5c-S0 | Independent computation | Solo |
| S1-S5 | Native prerequisite | Native independent |
| S1-stamp | Native prerequisite | S9 matched to native S1 |
| S5-stamp | Native independent | S9 matched to native S5 |
| S1c-S4c | Immediate prerequisite | Topical sibling |
| S1c-S2c | Immediate prerequisite | Distant prerequisite |
| S2c-S5c | Distant prerequisite | Independent computation |
| S3-S0 | All intermediates in shuffled order | Solo |
| S6-S7 | Forward dependency order | Reverse dependency order |
| S8c-S0 | Added paraphrase | Solo |
| S3-stamp | All intermediates in shuffled order | S9 matched to S3 |

Also display pointwise 95% intervals, including in the figures. Treat the split, position, sensitivity, heterogeneity and calibration analyses as descriptive. Exact two-sided McNemar tests condition on discordant correctness for a **single position** at a time. They test paired accuracy and assume independent observations across pairs. They do not incorporate between-design uncertainty. An order-averaged accuracy difference can be fractional for one observation, so no exact test pools both positions as independent trials.

### Bootstrap

All draws resample whole observations, keeping their ordered judgments together. The two procedures each use 12,000 draws and NumPy's linearly interpolated percentile bounds. Split by partition and task family before sampling. The fixed-observation bootstrap samples as many observations with replacement in each stratum as were eligible there. The hierarchical bootstrap first samples the same number of eligible designs with replacement within the stratum, then draws observations with replacement independently for each selected copy of a design. Each copy contributes its own eligible count. Normalize within each stratum to preserve its original share of eligible observations. This keeps the observed family and partition composition fixed, including when the comparison requires S2 or an ordered path.

Sort by observation ID. For an eligible ID set, seed NumPy's default generator with the sequence 202612125, the integer encoded by the first 16 hexadecimal characters of the SHA-256 of the newline-joined IDs, and a mode indicator of zero for the fixed-observation procedure or one for the hierarchical procedure. Contrasts on identical eligible sets reuse draws. The held-out structure estimate has just two designs per family. Sparse eligibility, small numbers of designs and a small number of influential cases can make the intervals unstable. With 12,000 draws, each adjusted tail contains roughly 25 draws.

### Development precision

[Planning estimates](derived/effects_precision.json) use the development SD of paired d(i). For a simple independent-draw projection divide by √n. For the design-aware projection, estimate within-design variance W from the pooled sample variances within designs. Estimate between-design variance G from the mean of six within-family sample variances of design means, less W/10, truncated below at zero. The projected variance in a partition with n observations from k balanced designs is W/n + G/k. Weight the two projected variances by 4/9 and 1/9 for the pooled variance. These assumptions transfer development variability to unseen designs and can fail. Normal-approximation 95% half-widths use 1.96 standard errors. An approximate 80%-power detectable difference uses 2.802 standard errors. The two-sided normal power projections at 0.02, 0.05 and 0.10 nat are planning aids only.

## Diagnostics and reproduction

The [level summaries](derived/effects_scores.csv) report accuracy, NLL, Brier, correct probability, clipping, ECE, selective risk and confidence. High confidence starts at 0.90 of maximum probability. `high_error_fraction` divides confident errors by all decisions in a row, while `high_risk` uses only high-confidence decisions. Calibration uses ten equal-width bins over [0,1], left-closed and right-open apart from including 1 in the final bin. ECE weights the absolute gap between accuracy and mean confidence in each bin by that bin's share. In [risk–coverage](derived/effects_risk.csv), retain highest confidence first, admitting ties as a unit. AURC sums each resulting error fraction weighted by the newly admitted fraction. For the order-averaged row, calibration and risk describe the mixture of the two positions with equal weight. Each joint variant supplies two predictions per observation. Solo supplies one.

[Paired comparisons](derived/effects_contrasts.csv) include Jensen–Shannon divergence in nats with equal mixing, and the largest absolute probability movement across the four options. Transition counts are from reference to test and use ordered pairs as the denominator. `confident_switch` requires a top-choice change and confidence of at least 0.90 on either side. `paired_orders` counts ordered pairs and `n` counts observations. [Individual paired effects](derived/effects_paired.csv) preserve the per-observation order averages.

[Subgroups](derived/effects_subgroups.csv) include each design, family, graph depth, number of direct parents, number of intermediates, presence of a multi-parent node, level, distractors and state-token bins. Level, distractors and depth also have within-family summaries. `far_distance` is the longest shortest-path distance eligible for S2, with an inapplicable category. `b2_far_distance` restricts to the same eligible B2 observations for immediate and distant effects. These describe the declared algorithm. They do not identify a neural pathway. For the primary contrast the family rows include pointwise observation and hierarchical intervals, and single-generator rows include observation intervals. Small cells and differences between task families limit cross-cell interpretation.

[Omissions](derived/effects_omissions.csv) remove each family and each generator in turn, averaging the remaining observations. [Tail checks](derived/effects_tails.csv) remove the largest one, five or 5% rounded up by absolute paired d(i), breaking ties by ascending ID. [Extreme cases](derived/effects_extremes.csv) list the ten largest absolute changes in each analysis set. The `trim_movement_*` columns use the same removal counts after ranking instead by the largest absolute change across options and positions. These diagnostics leave eligibility and the primary estimate unchanged.

Run the scripts from `phase3b/` after the corresponding wire audit. Use `--stage pilot`, `--stage development`, `--stage core` or `--stage final` for the respective analysis input, with separate output directories for intermediate reports if retained.

```bash
python3 -m unittest tests_effects
python3 effects.py --stage final
python3 plots_effects.py
```
