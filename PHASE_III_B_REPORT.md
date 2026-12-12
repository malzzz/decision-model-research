# Clef 2 • Do prerequisite questions help?

[Preregistration](PHASE_III_B_PREREGISTRATION.md) · [Locked design](https://github.com/malzzz/decision-model-research/commit/3fb17b3d76c367d92281c454dafc2c283b6f3b86) · [Journal](PHASE_III_B_JOURNAL.md) · [Reproduce](PHASE_III_B_REPRODUCE.md) · [Tables](phase3b/derived/) · [Raw responses](phase3b/raw/) · [Corpus](PHASE_III_A_CORPUS_CARD.md)

**The primary test was inconclusive.** On 720 held-out observations, asking about an immediate prerequisite improved mean anchor negative log-likelihood (NLL) by 0.0175 nats relative to asking an independent question of the same type. The 95% design-aware interval was **−0.0143 to +0.0502**. It crosses zero and extends beyond the preregistered ±0.020-nat equivalence band. A useful advantage remains possible. The experiment established neither superiority nor practical equivalence.

**The more reproducible benefit was lower probability loss when another question was present.** Both joint schemas beat solo NLL after multiplicity adjustment. Neither improved top-choice accuracy materially. Asking for *all* intermediate computations gave the largest supported gain over solo. Its gain over an equally large unrelated schema remained uncertain. The clearest behavioral asymmetry was positional. Swapping the auxiliary changed 26 winners with the anchor first and 165 with the anchor last.

**Operationally, treat these probabilities with caution.** On this synthetic workload the best of the three core schemas by NLL still had worse NLL and Brier score than uniform probabilities. Of 200 highly confident prerequisite-schema judgments, 94 were wrong. Renaming opaque identifiers changed almost a quarter of solo decisions.

## What was tested

Phase III-A v1.0.0 supplies two independent cases under shared rules, four-way anchors and a graph for a specific solution algorithm. S0 asks the anchor alone. S1 also asks about a randomly selected immediate parent of the target. S5 asks for the target computation on the separate case. The model receives the questions and choices without solutions. The same observations, anchor wording, option meanings and wire identifiers are held fixed. The primary common-length forms add generic selection instructions to the auxiliary to match length and absolute anchor spans. Native forms preserve the original wording.

Each joint comparison evaluates the anchor first and last. Compute each position's loss, then average the two **differences** within the observation. A positive gain favors the first named schema in the tables. For example, S1 versus S5 means NLL(S5) minus NLL(S1). Loss uses natural logs. No evaluated anchor gold probability needed the 10⁻¹² floor. The 10⁻⁸ and 10⁻¹⁵ sensitivity results leave the primary estimate unchanged.

The 480 development cases informed feasibility and precision only. The 480 unseen instances cover 48 designs previously seen in development. The 240 unseen-structure cases cover twelve entire held-out designs, only two per family. The combined estimate gives equal weight per held-out observation. We used 12,000 paired bootstrap draws within family and partition, resampling whole observations and, for the primary interval, resampling designs before observations. The order-specific and split-specific results are descriptive. The [analysis specification](phase3b/methods_effects.md) fixes the single primary test and twelve adjusted secondary tests.

## Primary estimate and solo comparison

| Partition | n | Solo NLL | S1 NLL | S5 NLL | S1 gain vs S5, 95% design interval | S1 gain vs solo |
|---|---:|---:|---:|---:|---:|---:|
| Development | 480 | 1.6140 | 1.5384 | 1.5538 | +0.0154 [−0.0264, +0.0597] | +0.0756 |
| New instances | 480 | 1.6851 | 1.6096 | 1.6130 | +0.0034 [−0.0388, +0.0482] | +0.0755 |
| New structures | 240 | 1.7663 | 1.7089 | 1.7546 | +0.0457 [+0.0040, +0.0914] | +0.0574 |
| **Combined holdout** | **720** | **1.7122** | **1.6427** | **1.6602** | **+0.0175 [−0.0143, +0.0502]** | **+0.0695** |

The fixed-corpus observation interval for the primary contrast was [−0.0048, +0.0395]. The relative NLL reduction was 1.05%. Brier improved by 0.0085 (1.03%, design interval −0.0051 to +0.0222), while accuracy changed by −0.35 percentage points [−2.15, +1.46]. The individual gain had median +0.0025, 5th and 95th percentiles −0.481 and +0.519, and was positive on 52.1% of primaries. The planning calculation estimated only 22% power for a 0.020-nat advantage.

![Paired gains and their empirical distribution](phase3b/plots/paired_effects.png)

| Combined holdout | Accuracy | Mean P(correct) | NLL | Brier | Mean confidence | ECE | Errors at ≥90% confidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo | 35.69% | 0.3314 | 1.7122 | 0.8374 | 60.26% | 24.57 pp | 62/122 |
| Immediate prerequisite | 35.42% | 0.3292 | 1.6427 | 0.8216 | 58.32% | 22.90 pp | 94/200 |
| Independent task | 35.76% | 0.3271 | 1.6602 | 0.8301 | 58.93% | 23.16 pp | 101/201 |
| Uniform | 25% expected | 0.2500 | 1.3863 | 0.7500 | 25% | — | — |

Relative to solo, S1 reduced NLL by 4.06% and Brier by 1.89%. S5 reduced them by 3.04% and 0.87%. Mean probability on the true answer fell slightly in both conditions. The lower logarithmic loss is compatible with softening some very costly mistakes. It does not establish better discrimination. ECE uses ten equal-width bins, and risk–coverage curves retain ties together. Joint confidence counts pool both orders, with paired inference at observation level.

![Calibration and risk versus retained coverage](phase3b/plots/calibration_risk.png)

[Scores and clipping](phase3b/derived/effects_scores.csv) · [Confidence bins](phase3b/derived/effects_calibration.csv) · [Selective risk](phase3b/derived/effects_risk.csv) · [Paired estimates](phase3b/derived/effects_contrasts.csv)

## Position, robustness and heterogeneity

Holding the anchor first, S1 versus S5 gained +0.0034 nats [−0.0097, +0.0162]. Holding it last, the gain was +0.0316 [−0.0266, +0.0913]. The last-minus-first interaction was +0.0281 [−0.0270, +0.0846]. **Position strongly affected how much the answers moved. Its effect on average correctness was uncertain.**

| Matched S5 → S1 | Winner flips | Corrected | Regressed | Wrong → different wrong | Mean / maximum probability movement | Mean JS, nats |
|---|---:|---:|---:|---:|---:|---:|
| Anchor first | 26/720 | 8 | 10 | 8 | 2.43 / 21.37 pp | 0.00090 |
| Anchor last | 165/720 | 45 | 48 | 72 | 12.68 / 92.05 pp | 0.02243 |

Movement is the largest absolute change over the four probabilities. The exact two-sided paired accuracy tests gave p = 0.815 and 0.836 respectively. In the held-out designs, the corresponding NLL gain was +0.0056 first and +0.0858 last. The unadjusted interaction there was +0.0802 [+0.0137, +0.1534]. The native held-out-design contrast was smaller, +0.0217 [−0.0170, +0.0617], with −3.75 pp accuracy change. A single favorable split is preliminary, especially given the reference checks below.

![Native and common forms by order](phase3b/plots/positions.png)
![Ordered correctness transitions](phase3b/plots/transitions.png)

The primary gain was positive in 32/60 designs, including 7/12 unseen designs. The extremes were patch ancestry B07 (−0.296) and cache refresh B08 (+0.308). Leaving out one design gave means from +0.0134 to +0.0219, leaving out one family +0.0106 to +0.0240. Removing the 36 largest absolute movements in paired NLL reduced the mean to +0.0100. The direction survived these omissions, but the magnitude depended on the tails.

![Family and generator effects](phase3b/plots/generators.png)

Across levels 1, 2 and 3 the gains were +0.0282, +0.0199 and +0.0044. Across noise settings they were +0.0229, +0.0406 and −0.0110. Gains were +0.0484 on 93 sequential graphs and +0.0129 on 627 branching graphs. Two direct parents gave +0.0002 and three gave +0.0322. Depth three accounted for 410 observations. The longest paths, many-parent cases and largest intermediate sets were sparse. There was no clear monotonic relation to state length or intermediate count. Comparisons between generators also change task type and difficulty.

![Depth, branching, distractors, distance and length](phase3b/plots/difficulty.png)

[Observation-level effects](phase3b/derived/effects_paired.csv) · [Subgroups](phase3b/derived/effects_subgroups.csv) · [Leave-outs](phase3b/derived/effects_omissions.csv) · [Tail sensitivity](phase3b/derived/effects_tails.csv)

## Does the computational relationship matter?

The table gives all twelve preregistered secondary contrasts. Intervals are design-aware, Bonferroni adjusted to 99.5833% each. The first five cover the full holdout. The rest use 288 hash-selected held-out observations or the eligible subset. The graph block also includes 96 separate development observations. S2 is a distant ancestor, S3 all intermediates shuffled, S4 a topical sibling, S6/S7 forward/reverse order, S8 a paraphrase and S9 a matched stamp lookup.

| Test versus comparator | n | Mean NLL gain | Adjusted interval | Accuracy change |
|---|---:|---:|---:|---:|
| S1 common vs solo | 720 | +0.0695 | +0.0145 to +0.1280 | −0.28 pp |
| S5 common vs solo | 720 | +0.0520 | +0.0044 to +0.0984 | +0.07 pp |
| S1 native vs S5 native | 720 | +0.0153 | −0.0289 to +0.0650 | −1.32 pp |
| S1 native vs S9 | 720 | +0.0079 | −0.0389 to +0.0554 | −0.83 pp |
| S5 native vs S9 | 720 | −0.0044 | −0.0477 to +0.0387 | +0.69 pp |
| S1 common vs S4 common | 288 | +0.0013 | −0.0513 to +0.0563 | +0.52 pp |
| S1 common vs S2 common | 212 | +0.00001 | −0.0666 to +0.0705 | +0.71 pp |
| S2 common vs S5 common | 212 | +0.0057 | −0.0603 to +0.0727 | −0.24 pp |
| S3 vs solo | 288 | +0.1299 | +0.0342 to +0.2456 | 0.00 pp |
| S6 vs S7 | 226 | +0.0168 | −0.0333 to +0.0716 | +2.43 pp |
| S8 common vs solo | 288 | +0.0320 | −0.0432 to +0.1112 | +0.35 pp |
| S3 vs S9 | 288 | +0.0556 | −0.0231 to +0.1491 | +1.22 pp |

**All-intermediate questions warrant follow-up.** S3 improved NLL by 7.55% over the same 288 solos, with similar point estimates for new instances (+0.1296) and new designs (+0.1305). It was the only adjusted lower bound above +0.020. Accuracy was exactly 36.11% on both sides, with 34 corrections and 34 regressions across the two orders. Much of the apparent loss gain also occurred with unrelated questions. Against matched S9 the pointwise interval was [+0.0008, +0.1180], and the adjusted interval included zero.

The native sensitivity estimates for S1 vs S4, S1 vs S2 and S2 vs S5 were −0.0057, −0.0056 and +0.0037. S6 and S7 yielded descriptive gains of +0.0606 and +0.0467 versus their stamps. Forward order produced 24 corrections and 13 regressions relative to reverse order across positions, an interesting accuracy signal with uncertain NLL support. No tested relationship distinguishes computational guidance from a generic perturbation or topical priming with confidence. Pointwise intervals appear in the plot.

![Dependency distances and ordered intermediates](phase3b/plots/dependency.png)

## When one input changes the truth

We evaluated 240 selected original–twin clusters including 96 from development. The holdout contains 96 new-instance and 48 new-structure pairs. A directed update requires probability on the old truth to fall **and** probability on the new truth to rise. An unchanged winner is a failure to update the label, even if the distribution moves correctly. Ordered scores are averaged inside the cluster.

| Held-out schema | Pairs | Original accuracy | Twin accuracy | Both correct | Directed update | Same winner |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 144 | 30.56% | 35.42% | 10.42% | 42.36% | 68.06% |
| S1 | 144 | 31.94% | 35.76% | 9.72% | 43.06% | 69.10% |
| S2 | 108 | 30.56% | 33.80% | 9.26% | 46.30% | 68.52% |
| S4 | 144 | 29.17% | 34.38% | 8.68% | 43.06% | 69.79% |
| S5 | 144 | 32.64% | 32.29% | 10.07% | 43.40% | 66.32% |

S1's directed-update difference from S5 was −0.35 pp [−5.21, +4.51]. Both-correct changed by −0.35 pp [−3.47, +2.43]. Even when S1 initially chose correctly, 51.1% of those ordered judgments kept the old winner after the edit. On the new-instance split S1 updated in the right probability direction 45.83% of the time, versus 37.50% on unseen structures. The S5 rates were 44.27% and 41.67%. There is no clear improvement in tracking changed evidence.

The mean S5−S1 gain across both members was +0.0286 nats when the selected prerequisite changed (80 pairs) and +0.0366 when it stayed fixed (64). The interaction was **−0.0080 [−0.0832, +0.0704]**. The split interactions were +0.0018 and −0.0244. Only eight held-out twins preserved *every* intermediate key. Their any-change interaction interval spanned −0.192 to +0.272. On trials where the auxiliary key was invariant, the auxiliary winner nonetheless changed in 22.66% of S1 and 13.19% of S5 judgments. A shared input can affect both predictions. None of these results identify a causal mediator.

![Twin sensitivity and changed-prerequisite interaction](phase3b/plots/counterfactual.png)

[Pair-level measurements](phase3b/derived/counterfactual_pairs.csv) · [Summary by order and split](phase3b/derived/counterfactual_summary.csv) · [Clustered intervals](phase3b/derived/counterfactual_effects.csv)

## When only the names change

The 200 synthetic execution-semantics cases have bijectively renamed counterparts with identical correct answers. Eighty pairs belong to development. Across the other 120, solo winners changed on **28/120**. S1 changed 53/240 ordered winners and S5 changed 47/240.

| Held-out schema | Agreement | Accuracy before → after | Median / peak movement | Mean JS | Δ Brier | Δ NLL |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 76.67% | 35.83% → 36.67% | 9.88 / 41.67 pp | 0.0153 | −0.0090 | −0.0147 |
| S1 | 77.92% | 37.08% → 37.08% | 8.92 / 41.47 pp | 0.0124 | −0.0034 | −0.0071 |
| S5 | 80.42% | 35.83% → 35.00% | 9.39 / 39.70 pp | 0.0132 | −0.0101 | −0.0151 |

Here Δ means renamed minus original. S1 agreement was 76.88% for new instances and 80% for new structures. S1 reduced mean probability movement by 1.19 pp versus solo [0.18, 2.25], yet its agreement advantage was +1.25 pp [−5.42, +8.33]. Renaming changed the estimated S5−S1 gain by −0.0081 nats [−0.0434, +0.0263]. No high-confidence pair disagreed, but only six solo and ten ordered pairs per joint schema qualified. Renaming changed length by 13.1 tokens on average in absolute value. Only four of the 120 solo pairs matched length. We can establish lack of invariance to the rename operation without isolating the role of position versus identifier text.

![Correct-answer probabilities before and after renaming](phase3b/plots/naming.png)

[Raw pair metrics](phase3b/derived/naming_pairs.csv) · [Split summaries](phase3b/derived/naming_summary.csv) · [Paired effects](phase3b/derived/naming_effects.csv)

## Do correct auxiliaries predict better anchors?

The immediate question was correct on 638/1,440 held-out ordered trials. The table counts increases and decreases in true-answer probability. There were no ties.

| S1 auxiliary | Improved vs solo | Degraded vs solo | Improved vs S5 | Degraded vs S5 |
|---|---:|---:|---:|---:|
| Correct | 325 | 313 | 345 | 293 |
| Incorrect | 420 | 382 | 385 | 417 |

The unadjusted NLL gain versus solo was +0.0681 when the auxiliary was correct and +0.0706 when wrong. After controlling for solo probability and NLL, generator fixed effects, order, level, noise and partition, a correct S1 auxiliary was associated with **+0.0626 nats** of additional solo-relative gain [0.0088, 0.1164]. The two separate estimates were +0.0566 and +0.0657, each with a range spanning zero. Against S5 the adjusted slope was +0.0500 [−0.0027, +0.1028]. The continuous auxiliary-probability slope versus solo was +0.0820 [−0.0076, +0.1715].

The corresponding correctness slopes versus solo for S4 and S5 were −0.0022 and +0.0045. Matched slope differences S1−S4 and S1−S5 were +0.0367 [−0.0513, +0.1247] and +0.0581 [−0.0178, +0.1340]. These approximate generator-clustered intervals are exploratory. S4 and S2 include eligible original cases measured for twins as well as graph-sample records. They have different coverage. The S1 result depends on adjustment, and neither the auxiliary's correctness nor case difficulty was randomized.

![Auxiliary correctness, probability direction and adjusted slopes](phase3b/plots/auxiliary.png)

[Per-order scores](phase3b/derived/auxiliary_pairs.csv) · [Direction counts](phase3b/derived/auxiliary_counts.csv) · [Regression estimates](phase3b/derived/auxiliary_slopes.csv) · [Methods](phase3b/methods_extensions.md)

## How much survived BF16 verification?

The [frozen random panel](phase3b/manifest/bf_random.json) included 24 observations, two per family and confirmatory partition. Its 120 anchor judgments and 96 auxiliary judgments used the identical token sequences on the Mac and Linux. The [separate diagnostic panel](phase3b/derived/bf_selection.json) comprised 19 observations including three high-confidence reversals, four improvements, four regressions, four stable cases and four long inputs. Missing a fourth qualifying high-confidence case did not trigger threshold relaxation.

| Panel | Anchor agreement | Auxiliary agreement | Median maximum probability gap | Worst gap | Sign of S1 gain matched |
|---|---:|---:|---:|---:|---:|
| Random | 102/120 | 80/96 | 4.36 pp | 27.76 pp | 18/24 |
| Selected | 89/95 | 68/76 | 4.21 pp | 43.59 pp | 17/19 |

On the random panel, the S5−S1 NLL gain standardized to the 2:1 holdout mix was −0.0058 on Q8 and −0.0119 on BF16. The paired BF16 minus Q8 difference was −0.0061 [−0.0346, +0.0235]. Neither estimate resolved a prerequisite advantage. On the twelve new-structure observations alone, the Q8 gain was +0.0527 versus −0.0266 on BF16. Two cases per stratum give fragile intervals. The full Mac estimate and this smaller matched-panel estimate have different denominators.

The S1 gain over solo shrank from +0.0750 on Q8 to +0.0185 on BF16. The corresponding S5 gain fell from +0.0808 to +0.0304. The BF16 intervals for both included zero. Among six ordered Q8 S1/S5 winner changes in the random panel, two reproduced the same transition on BF16. In the selected panel three of seven did. The two selected-panel mean S5−S1 gains were both close to +0.05, despite an individual effect difference of 1.54 nats. That selection favors extremes. It cannot estimate the prevalence of a benefit.

![Paired Q8 and BF16 numerical checks](phase3b/plots/bf16.png)

The BF16 panel is a paired implementation check on the same observations. Device, precision, execution code and kernels change together. Neither quantization alone nor an architectural mechanism can be isolated by this comparison. [Field distributions](phase3b/derived/bf_fields.csv) · [Transitions](phase3b/derived/bf_effects.csv) · [Numerical summaries](phase3b/derived/bf_summary.json)

## Baselines and applications

Uniform guesses give 25% expected accuracy, NLL 1.3863 and Brier 0.7500. Predicting the most common **meaning** observed in each generator's ten development inputs gave 28.33% accuracy on new instances. The add-one-smoothed frequencies achieved NLL 1.4496 and Brier 0.7768, better losses than S1 on those instances (1.6096 and 0.8143) despite lower accuracy. The hard one-hot majority assigns zero to every mistake and gives floor-dependent NLL 19.80. Its smoothed version is more informative for probability quality. Unseen designs used uniform fallback without access to their test keys. On the 36 development probes, solo accuracy fell from 10/36 to 9/36 with rules alone and 8/36 with the omission marker. NLL was 1.702, 1.512 and 1.634 respectively. These shifts are too small and the sample too limited to prove a shortcut or establish evidence use. [Baselines and counts](phase3b/derived/baselines.json)

| Held-out family, 120 each | Solo accuracy | S1 accuracy | S1 NLL | S1 Brier | S1 gain over S5 |
|---|---:|---:|---:|---:|---:|
| A · composition | 21.67% | 19.17% | 1.627 | 0.863 | +0.052 |
| B · state and time | 33.33% | 34.17% | 1.927 | 0.925 | −0.015 |
| C · accounting | 43.33% | 43.33% | 1.271 | 0.683 | +0.008 |
| D · execution semantics | 35.83% | 37.08% | 1.464 | 0.772 | +0.027 |
| E · memory relevance | 39.17% | 35.83% | 1.781 | 0.844 | +0.038 |
| F · belief revision | 40.83% | 42.92% | 1.786 | 0.843 | −0.005 |

Only C beat uniform on both S1 losses at family level. Its 43% accuracy remains inadequate for autonomous accounting, and the supplied deterministic rules already solve it. C is the most promising candidate for a supervised triage study where semantic interpretation precedes exact code. D needs stronger invariance before relying on trace labels. F's top-label accuracy obscures poor probability quality. None of these experiments establish deployment readiness for real transactions, persistent memory or autonomous decisions.

## Operating envelope

The actual Intel Mac Pro reported **176 GiB of host RAM**. The two Vega II Duo boards provided four independently addressed 32 GB Metal devices. Two bounded Q8 mixed-precision servers each used one bridged pair with a single client, 4,096-token context, batch and physical microbatch, 41/41 layers offloaded, and a host-mapped embedding table. No serving code was modified. Fresh qualification compared six distinct prompts including the longest cases against the four-device deployment. All distributions agreed exactly. Three 5,164-token negative tests failed explicitly as intended.

The [audit](phase3b/derived/audit_final.json) joined **27,432 named cells to 26,937 unique scheduled requests** outside capacity qualification, preserving all 495 aliases. Each successful response matched the offline state, complete token sequence, ordered spans and single head call. All 260 scheduled drift sentinels reproduced the tested answer distributions. The two unexpected HTTP 500s occurred on different replicas, one 848-token core request and one 963-token graph control. The error guards against a nonfinite score. Both passed unchanged after worker reload. The cause is unresolved. The primary and secondary samples are complete. Preserve both failed rows when estimating reliability.

| Workload | Tests | Records/s | Decisions/s | Input tokens/s | Median / p95 / p99 HTTP seconds |
|---|---:|---:|---:|---:|---:|
| Confirmatory core | 3,600 | 1.79 | 3.21 | 1,172 | 1.05 / 1.45 / 2.50 |
| Native and stamp | 9,306 | 1.74 | 3.48 | 1,186 | 1.08 / 1.49 / 2.53 |
| Graph | 7,942 | 1.38 | 5.47 | 1,227 | 1.28 / 2.44 / 3.90 |
| Counterfactual | 2,592 | 1.73 | 3.31 | 1,174 | 1.10 / 1.48 / 2.50 |
| Renaming | 1,000 | 1.38 | 2.48 | 1,228 | 1.26 / 2.59 / 3.43 |
| All including development | 26,937 | 1.60 | 4.04 | 1,198 | 1.11 / 2.00 / 3.30 |

![Latency scaling by length and number of decisions](phase3b/plots/performance.png)

Active service took 4.67 hours for 67,923 decisions and 20,125,003 encoded tokens. Summed worker-block wall time including qualification and reloads was 4.77 hours, or 19.07 allocated GPU-hours. Elapsed time from the first capacity run through shutdown was 4 h 54 min 33 s, including gaps for audits and recovery. BF16 took 18 min 16 s concurrently on a separate Linux CPU. The mean traced decode interval of 1,226 ms accounted for almost all of the 1,229 ms mean HTTP latency. The fit and timings include several questions, different tasks and different lengths. They cannot isolate the cost of the head.

At 512–767 tokens median latency was 1.06 s. At 2,816–3,071 tokens it was 4.78 s. The one-, two- and 23-field medians were 0.97, 1.09 and 4.78 s, with length confounded. Phase II sustained 6.72 decisions/s on short three-field records and reached 7.53 in a burst. The present mix averaged 747 tokens and 2.52 fields, so the rates answer different workload questions. These are closed-loop saturation measurements, not guaranteed arrival rates.

Peak sampled video use on the four devices in registry order was 19.96, 20.39, 20.13 and 20.68 GiB, with an aggregate simultaneous peak of 81.11 GiB. The smallest sampled free value was 9.82 GiB. Aggregate worker RSS peaked at 75.26 GiB, potentially counting shared pages twice. Swap remained unused. Core HTTP busy shares were 99.4% and 97.9%. Device-wide mean utilization counters in the same core block were 18%, 22%, 42% and 47%. They do not measure individual worker utilization or establish a bottleneck.

[Block times and memory](phase3b/derived/throughput.csv) · [Replica occupancy](phase3b/derived/replicas.csv) · [Length and count bins](phase3b/derived/latency.csv) · [Raw telemetry](phase3b/raw/)

## Twelve conclusions

1. **Prerequisite versus independent computation.** Inconclusive. The mean gain was +0.0175 nats with uncertainty including both zero and a useful benefit.
2. **Versus solo.** The prerequisite reduced NLL by +0.0695 nats. The independent task also reduced it. Neither result establishes prerequisite-specific facilitation.
3. **Dependency versus topic.** S1 versus S4 was essentially flat in the sample. Its uncertainty does not establish equivalence.
4. **Distance.** No convincing immediate-versus-distant gradient. Sparse long paths limit interpretation.
5. **Ordering.** Forward order gained 2.43 accuracy points, but its NLL interval included zero. Putting the auxiliary before the anchor substantially increased distribution movement.
6. **Unseen designs.** There was a positive pointwise result on twelve designs, concentrated in the anchor-last condition and weaker in native wording. Generalization remains preliminary.
7. **Counterfactual relevance.** The interaction was close to zero with a wide interval. Most target-changing edits did not change the winner.
8. **Auxiliary correctness.** Adjusted auxiliary correctness was associated with greater S1 improvement over solo. The difference from the independent-question association was unresolved. No mediation claim follows.
9. **Identifier invariance.** Failed on these cases. Renaming changed 23.3% of solo winners. A prerequisite did not reliably prevent this.
10. **BF16 verification.** Neither implementation showed a clear S1 advantage over S5 in the random panel. The gain over solo was smaller on BF16, and many individual winner changes did not reproduce.
11. **Application prospects.** Accounting merits controlled follow-up. None of the six families meets a convincing autonomous-use standard here.
12. **Mac Pro throughput.** Plan around 1.6 records/s and 4.0 decisions/s for this mix with two GPU pairs. Include monitoring, replay of failed requests and workload-specific latency tests.

**Interpretation.** The evidence supports schema sensitivity and shows that joint questions can lower probability loss. The preregistered standard for H2 was not met. H3 remains unproven. The data do not cleanly distinguish H0 from H1. The causal backbone's changed prefix is one possible explanation for greater anchor-last movement. The [Phase II interventions](phase2/mechanism_results.md) motivate that hypothesis, but this phase measured no activations. A useful follow-up would pair the all-intermediates schema with an equally large independent computation, control for probability calibration separately and add independently authored designs. No such experiment was run here.
