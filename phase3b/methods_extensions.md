# Supplementary analyses for III-B3, B4 and B5

The following exploratory comparisons use pointwise intervals. They do not enter the confirmatory decision rule or establish causal mediation. Execute `python3 extensions.py` from `phase3b/` after the score audit. Run `python3 -m unittest tests_extensions` for synthetic checks of the estimands. The script reads `derived/scored.jsonl.gz` and only uses frozen keys from the canonical files for grouping and consistency checks. It performs no inference.

## Inputs and statistical units

Here S1, S2, S4 and S5 refer to common-length paired schemas. S0 is solo. Every comparison needs the full S0/S1/S5 set and both orders of the schema being compared on each member. S2 and S4 use only available complete pairs. Eligibility and request coverage can differ across schemas. Unselected conditions receive no imputation. Duplicate rows for the same cluster, member type and named variant are errors.

Use natural logs and floor probabilities at 1e−12 for NLL. Brier is the sum of the four squared deviations from the one-hot target. The top label is the maximum probability, with ties assigned to the alphabetically first letter. Jensen–Shannon divergence (JSD) uses natural logs and equal weights. The two members of each pair have the same anchor option map, which permits a direct comparison of their probabilities. The absolute movement for a pair is the largest absolute difference over those four options.

All tables report each observed partition and, when both held-out partitions are available, a combined `confirmatory` subset that excludes development. Figures show that combined subset when available. The development subset is suitable for testing the analysis pipeline. All plots and tables omit unmeasured groups. The scores of a twin or a renamed case never enter the primary sample separately.

## B3 and B4 uncertainty

The `*_pairs.csv` tables contain the ordered comparisons. `*_summary.csv` gives order-specific and combined descriptive summaries, including peak movement across all included orders. For each `*_effects.csv` estimate, average metrics over both anchor positions within each cluster after scoring both members. Use one solo result. In differences against solo, subtract the solo metric once from the two-order average, with signs as defined below. Reuse the original–edit pairing in every bootstrap draw.

Each pointwise 95% percentile interval uses 10,000 deterministic draws. The seed derives from the first eight SHA-256 bytes of a label containing the analysis, split, schema, subgroup and resampling mode. `obs` resamples whole clusters with replacement within split and family. `design` first resamples generators within those strata, then independently samples clusters with replacement for each selected copy, using that generator's eligible size. Normalize within stratum to preserve its original share. Subgroup means use their own eligible records. For a changed-minus-invariant interaction, draw from the full set and recompute both subgroup means within a shared draw. Empty subgroup draws are left undefined. Report valid counts, suppressing interval bounds when fewer than 95% of draws are defined. Sparse strata can return degenerate bounds. In particular, the held-out structure subset of family D has only two designs.

A field named `change_*` gives edited minus original. A `*_delta_vs_S5` rate subtracts the S5 value from the studied value. A `*_reduction_vs_S5` subtracts the studied loss or movement from S5, so positive is better. S0 comparisons use the same convention. Where S2 or S4 is available only for a subset, these paired differences use that same subset for the comparator.

## B3 · Input counterfactuals

[Ordered comparisons](derived/counterfactual_pairs.csv) · [Rates by position](derived/counterfactual_summary.csv) · [Intervals](derived/counterfactual_effects.csv) · [Figure](plots/counterfactual.png)

* `directed` requires the original correct label's probability to fall strictly **and** the new correct label's probability to rise strictly after the edit. `margin_shift` is the sum of the two signed movements in those directions. `new_over_old` indicates a positive margin shift, which can occur when only one probability moves correctly.
* `same_top` records a failure to change the top label. A change can still be incorrect. `both_correct` requires the model to win on both members in the same order. The summaries also report the unchanged-label rate conditional on original correctness.
* `pair_nll` gives the equally weighted loss on the two members. Report separate original and edited performance as well. The primary descriptive interaction here takes the S5 minus S1 pair-mean NLL gain on clusters with changed S1 auxiliary keys and subtracts that gain on clusters with invariant S1 auxiliary keys. Include the analogous comparison to solo. `immediate_interaction` denotes this grouping. `any_interaction` uses any changed ancestor key in the entire declared graph. Changes to a raw intermediate that stay in the same response category do not count.
* `aux_invariant` restricts to cases where the given auxiliary's correct label is unchanged. An auxiliary top-label switch on this subset is unnecessary for correctness, although one prediction can still improve over the other.

The one-leaf edits were deliberately chosen to change the target. Their frequencies do not estimate the prevalence of these events in an unselected workload. The subgroup labels describe changes in ground truth. They do not identify a causal path in the decision model.

## B4 · Identifier invariance

[Ordered comparisons](derived/naming_pairs.csv) · [Rates by position](derived/naming_summary.csv) · [Intervals](derived/naming_effects.csv) · [Figure](plots/naming.png)

Each synthetic family D record is paired with a bijective identifier substitution. Use S0, S1 and S5. Positive `same_top_delta_vs_S0` indicates more agreement under the studied schema. Positive `max_abs_reduction_vs_S0` and `jsd_reduction_vs_S0` indicate less movement. A high-confidence pair has maximum probability at least 0.90 on either member. The summary reports the disagreement count and its rate among such pairs. The effect table's `hc_disagreement` uses all ordered pairs as the denominator. The S1 row's `effect_change_vs_S5` gives the renamed S5−S1 NLL difference minus the original difference. An identifier substitution can also change encoded length. The summaries quantify this potential confound.

## B5 · Association with correct auxiliary answers

[Ordered rows](derived/auxiliary_pairs.csv) · [Direction counts](derived/auxiliary_counts.csv) · [Adjusted slopes](derived/auxiliary_slopes.csv) · [Figure](plots/auxiliary.png)

Use only primary observations. Separate S1, S2, S4 and S5. For each anchor position, compute the change in correct-answer probability and NLL gain against solo and same-position S5. Positive values mean a higher correct probability or lower loss under the studied schema. Exclude the identity comparison of S5 to itself. Cross auxiliary correctness with positive, negative and exactly zero probability change. Counts describe ordered judgments, so one cluster can appear in both correctness groups.

Fit separate linear models for each gain outcome and for two predictors, the auxiliary top-label correctness indicator and the auxiliary probability of its correct label. The slope on the probability scale is for a one-unit change. Controls are solo NLL and solo probability, generator fixed effects (absorbing family), anchor position and categorical structural level, noise level and split. Residualize each predictor and outcome on the controls and fit a single slope. Where the predictor has no residual variation or degrees of freedom are insufficient, report no estimate. Compare the S1 slope for solo gains against S4 and S5 on their respective overlapping samples. Subtract paired influence contributions before estimating the slope difference's uncertainty.

The `obs` and `design` columns give separate one-way cluster sandwich estimates by original observation and by generator. Use CR1 scaling G/(G−1) × (N−1)/(N−K), with cluster count G, number of ordered rows N, and fitted rank K including the predictor. Normal 95% intervals are approximate and especially fragile with few designs. The two answers come from the same pass and may share unmeasured difficulty. An adjusted association is observational.
