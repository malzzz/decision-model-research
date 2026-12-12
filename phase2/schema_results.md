# Phase II-C • Anchor sensitivity

Each of 100 observations was evaluated under 11 conditions. Every comparison uses the same four answer meanings and one target per observation. [Corpus and controls](corpus_notes.md) describes how to read the questions. Only the anchor is scored here. The blinded [commitment labels](data/commitment_blind.json) agreed with the fixture key on all 20 cases.

## How much of the gain was facilitation?

Replacing the unrelated field with a complementary field changed accuracy from 71% to 74%. The solo anchor scored 73%. Of 3 corrections, 2 restored answers that were already correct alone (`precedence-06`, `ballots-01`). Only `revisions-03` improved on the solo result. C2 lost 0 previously correct C3 answers. The small number of discordant correctness outcomes leaves considerable uncertainty (two-sided exact McNemar p = 0.250, supplementary check).

To probe concentration after inspecting the results, we omitted the two largest probability shifts for this comparison (`precedence-06`, `revisions-03`). Across the other 98 observations the accuracy change was +1.02 points, the Brier change was -0.010 and the NLL change was -0.012. This is a post hoc sensitivity check. All main tables retain the full sample.

## Integrity checks

The analysis verified 1,100 distinct requests against their serialized body digests. State token hashes matched across variants of each observation. Every head received the same token fingerprint as the encoder in one complete call with valid question and option spans. The C2, C6, C7, C8 and C9 token counts matched within all 100 observations.

The server canonicalizes choice keys. Reversing their insertion order (C7) reproduced 100/100 C2 token fingerprints and 100/100 full answer objects. C9 moves option meanings across sorted letter IDs. The score mapping restores the original meanings. Letter identity and option position remain confounded in that comparison.

## Metrics by condition

Confidence is the largest option probability. The API also returns a separate confidence field, which is unused. Brier is the sum of squared errors across four probabilities. Negative log-likelihood (NLL) uses natural logs and floors the true class probability at 10⁻¹⁵. Lower losses are better. Expected calibration error (ECE) uses ten fixed equal-width confidence bins. Area under the risk–coverage curve (AURC) integrates error rate as coverage grows, adding complete ties at each threshold.

| Condition | Input tokens, mean | Accuracy | Brier | NLL | Confidence if correct | If wrong | Errors ≥90% / predictions ≥90% | ECE | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 Solo | 227.3 | 73% | 0.354 | 0.682 | 91.8% | 59.6% | 4/61 | 0.103 | 0.064 |
| C1 Topical | 329.1 | 72% | 0.328 | 0.614 | 91.3% | 55.3% | 1/57 | 0.109 | 0.062 |
| C2 Complement | 331.2 | 74% | 0.328 | 0.617 | 90.1% | 56.0% | 1/57 | 0.094 | 0.057 |
| C3 Unrelated | 329.3 | 71% | 0.364 | 0.673 | 91.4% | 58.7% | 1/57 | 0.115 | 0.073 |
| C4 Misleading | 332.3 | 73% | 0.357 | 0.674 | 90.0% | 58.8% | 2/55 | 0.085 | 0.073 |
| C5 Paraphrase added | 332.3 | 72% | 0.356 | 0.674 | 92.5% | 60.4% | 2/60 | 0.122 | 0.067 |
| C6 Order reversed | 331.2 | 72% | 0.347 | 0.654 | 91.3% | 57.7% | 1/56 | 0.124 | 0.063 |
| C7 Wire order | 331.2 | 74% | 0.328 | 0.617 | 90.1% | 56.0% | 1/57 | 0.094 | 0.057 |
| C8 IDs renamed | 331.2 | 73% | 0.338 | 0.632 | 90.7% | 57.4% | 1/56 | 0.099 | 0.061 |
| C9 Slots rotated | 331.2 | 74% | 0.325 | 0.603 | 89.8% | 57.3% | 1/56 | 0.089 | 0.060 |
| C10 Solo reworded | 228.1 | 73% | 0.362 | 0.685 | 93.2% | 62.6% | 4/65 | 0.119 | 0.067 |

## Paired comparisons

Rows point from reference to alternative. C2 versus C3 is the primary comparison of complementary and unrelated questions. Each adds one field in the same position. C4 versus C3 isolates the change in framing of the stamp question more closely than comparing to the solo anchor. C6 reverses randomized order. The first → last row reorients each C2 and C6 pair so the anchor consistently moves later. C2 → average evaluates an equal probability average of both orders, which needs two calls.

Each row contains 100 pairs, so counts also give percentages. W→W means the top choice changed between wrong options. Δ accuracy is in percentage points. A positive loss difference indicates worse predictions. Brackets are pointwise 95% percentile intervals from 20,000 bootstrap resamples of entire observations, using the same resampled IDs across conditions. They cannot represent uncertainty about new task families. No correction for multiple comparisons was applied. Interpret secondary contrasts as exploratory. A bootstrap interval of [0, 0] for no observed events does not establish zero population risk.

| Pair | Flips | W→R | R→W | W→W | Δ accuracy | Δ Brier | Δ NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 → C1 | 3 | 0 | 1 | 2 | -1.0 [-3.0, 0.0] | -0.027 [-0.052, -0.006] | -0.069 [-0.118, -0.026] |
| C0 → C2 | 3 | 1 | 0 | 2 | 1.0 [0.0, 3.0] | -0.026 [-0.063, 0.003] | -0.065 [-0.174, 0.012] |
| C0 → C3 | 3 | 0 | 2 | 1 | -2.0 [-5.0, 0.0] | 0.009 [-0.022, 0.043] | -0.010 [-0.068, 0.049] |
| C0 → C4 | 4 | 1 | 1 | 2 | 0.0 [-3.0, 3.0] | 0.002 [-0.023, 0.028] | -0.009 [-0.050, 0.032] |
| C0 → C5 | 4 | 0 | 1 | 3 | -1.0 [-3.0, 0.0] | 0.002 [-0.029, 0.029] | -0.008 [-0.105, 0.062] |
| C3 → C2 | 6 | 3 | 0 | 3 | 3.0 [0.0, 7.0] | -0.035 [-0.081, 0.003] | -0.056 [-0.140, 0.013] |
| C3 → C4 | 7 | 3 | 1 | 3 | 2.0 [-2.0, 6.0] | -0.007 [-0.035, 0.016] | 0.001 [-0.046, 0.052] |
| C2 → C6 | 5 | 1 | 3 | 1 | -2.0 [-6.0, 2.0] | 0.019 [-0.015, 0.060] | 0.037 [-0.046, 0.153] |
| C2 → C7 | 0 | 0 | 0 | 0 | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| C2 → C8 | 5 | 0 | 1 | 4 | -1.0 [-3.0, 0.0] | 0.010 [-0.004, 0.025] | 0.015 [-0.009, 0.041] |
| C2 → C9 | 7 | 1 | 1 | 5 | 0.0 [-3.0, 3.0] | -0.003 [-0.027, 0.017] | -0.015 [-0.058, 0.024] |
| C0 → C10 | 3 | 1 | 1 | 1 | 0.0 [-3.0, 3.0] | 0.007 [-0.030, 0.045] | 0.002 [-0.110, 0.093] |
| first → last | 5 | 1 | 3 | 1 | -2.0 [-6.0, 2.0] | -0.015 [-0.055, 0.019] | -0.046 [-0.159, 0.037] |
| C0 → C6 | 5 | 1 | 2 | 2 | -1.0 [-5.0, 2.0] | -0.007 [-0.030, 0.014] | -0.028 [-0.076, 0.016] |
| C0 → C7 | 3 | 1 | 0 | 2 | 1.0 [0.0, 3.0] | -0.026 [-0.063, 0.003] | -0.065 [-0.174, 0.012] |
| C0 → C8 | 4 | 1 | 1 | 2 | 0.0 [-3.0, 3.0] | -0.016 [-0.047, 0.012] | -0.050 [-0.148, 0.024] |
| C0 → C9 | 6 | 2 | 1 | 3 | 1.0 [-2.0, 4.0] | -0.029 [-0.074, 0.008] | -0.080 [-0.192, 0.010] |
| C1 → C2 | 6 | 2 | 0 | 4 | 2.0 [0.0, 5.0] | 0.001 [-0.036, 0.030] | 0.003 [-0.075, 0.062] |
| C3 → C5 | 5 | 2 | 1 | 2 | 1.0 [-2.0, 5.0] | -0.007 [-0.043, 0.022] | 0.001 [-0.071, 0.064] |
| C2 → average | 3 | 0 | 2 | 1 | -2.0 [-5.0, 0.0] | 0.004 [-0.011, 0.021] | -0.005 [-0.035, 0.025] |

## Distribution changes

Move is the largest absolute change across corresponding options for one observation, expressed in percentage points. JS is Jensen–Shannon divergence using natural logs. Neither quantity measures whether the answer improved. C0 comparisons against multi-question variants include an increase in prompt length. The mean token difference is signed.

| Pair | Δ tokens | Median move | 95th pct. | Maximum | Largest case | Moves >10 pp | Mean JS, nats |
|---|---:|---:|---:|---:|---|---:|---:|
| C0 → C1 | +101.8 | 1.88 | 15.14 | 30.44 | orientation-06 | 16 | 0.00479 |
| C0 → C2 | +104.0 | 1.75 | 15.03 | 67.63 | revisions-03 | 16 | 0.00820 |
| C0 → C3 | +102.0 | 1.08 | 18.77 | 74.82 | precedence-06 | 10 | 0.00776 |
| C0 → C4 | +105.0 | 1.13 | 20.26 | 44.47 | revisions-03 | 14 | 0.00663 |
| C0 → C5 | +105.0 | 0.98 | 17.43 | 48.04 | revisions-03 | 10 | 0.00911 |
| C3 → C2 | +1.9 | 1.94 | 19.33 | 73.42 | precedence-06 | 15 | 0.01077 |
| C3 → C4 | +3.0 | 1.06 | 13.80 | 62.01 | precedence-06 | 7 | 0.00542 |
| C2 → C6 | +0.0 | 2.38 | 19.44 | 67.72 | revisions-03 | 21 | 0.01101 |
| C2 → C7 | +0.0 | 0.00 | 0.00 | 0.00 | — | 0 | 0.00000 |
| C2 → C8 | +0.0 | 0.84 | 10.74 | 29.36 | precedence-11 | 7 | 0.00233 |
| C2 → C9 | +0.0 | 2.22 | 20.06 | 39.05 | orientation-19 | 20 | 0.00775 |
| C0 → C10 | +0.8 | 1.35 | 17.34 | 58.05 | revisions-03 | 9 | 0.00908 |
| first → last | +0.0 | 2.38 | 19.44 | 67.72 | revisions-03 | 21 | 0.01101 |
| C0 → C6 | +104.0 | 2.25 | 21.51 | 25.15 | orientation-15 | 19 | 0.00704 |
| C0 → C7 | +104.0 | 1.75 | 15.03 | 67.63 | revisions-03 | 16 | 0.00820 |
| C0 → C8 | +104.0 | 2.10 | 16.49 | 39.16 | revisions-03 | 15 | 0.00745 |
| C0 → C9 | +104.0 | 2.09 | 26.30 | 52.38 | orientation-06 | 28 | 0.01425 |
| C1 → C2 | +2.1 | 2.37 | 18.16 | 65.01 | revisions-03 | 14 | 0.00794 |
| C3 → C5 | +3.0 | 1.73 | 13.37 | 75.20 | precedence-06 | 8 | 0.01059 |
| C2 → average | +0.0 | 1.19 | 9.72 | 33.86 | revisions-03 | 5 | 0.00251 |

![Anchor probability shifts over individual observations](plots/schema_interference.png)

## Heterogeneity and sensitivity

Each family has 20 observations, so a single changed outcome moves family accuracy by five points. Family rows are descriptive. The final column recalculates the primary contrast after omitting that family entirely.

| Family | C3 → C2 flips | W→R | R→W | Δ accuracy | Δ NLL | Δ accuracy in other 80 |
|---|---:|---:|---:|---:|---:|---:|
| Ballots | 1 | 1 | 0 | +5.0 | -0.030 | +2.50 |
| Commitment | 0 | 0 | 0 | +0.0 | +0.008 | +3.75 |
| Orientation | 3 | 0 | 0 | +0.0 | -0.041 | +3.75 |
| Precedence | 1 | 1 | 0 | +5.0 | -0.054 | +2.50 |
| Revisions | 1 | 1 | 0 | +5.0 | -0.161 | +2.50 |

![Flips and accuracy differences by task family](plots/schema_families.png)

## Holding the anchor position fixed

These 50-pair subsets each contain ten observations per family. The C2 and C3 comparisons keep the target in the same place within an observation. C0 contains a single question, so its position changes when a second question is prepended. These are exploratory comparisons.

| Pair | Location in the paired schema | Flips | W→R | R→W | Δ accuracy, pp | Median move, pp | Mean Δ tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| C0 → C3 | first | 0 | 0 | 0 | 0.0 [0.0, 0.0] | 0.89 | +102.0 |
| C0 → C3 | last | 3 | 0 | 2 | -4.0 [-10.0, 0.0] | 1.61 | +102.0 |
| C3 → C2 | first | 2 | 0 | 0 | 0.0 [0.0, 0.0] | 1.63 | +1.9 |
| C3 → C2 | last | 4 | 3 | 0 | 6.0 [0.0, 14.0] | 2.49 | +2.0 |
| C3 → C4 | first | 1 | 0 | 0 | 0.0 [0.0, 0.0] | 0.61 | +3.0 |
| C3 → C4 | last | 6 | 3 | 1 | 4.0 [-4.0, 12.0] | 1.43 | +3.0 |

## Screening for instability

Before computing outcomes we fixed a flag at C0 confidence below 90%. Each observation counts once if any of C1–C5 changes its C0 answer. IDs 11–20 of each family form a designated 50-case check subset. No labels or outcomes were used to fit a threshold. The five smaller rows cover the full 20 cases per family. A confident but wrong decision can remain stable on every intervention. Flagging instability and detecting errors are different tasks.

| Group | Flagged | Flips among flagged | Flips among unflagged | Share of affected cases caught |
|---|---:|---:|---:|---:|
| All | 39/100 | 10/39 | 1/61 | 90.9% |
| Held Out | 17/50 | 3/17 | 0/33 | 100.0% |
| Ballots | 16/20 | 2/16 | 0/4 | 100.0% |
| Commitment | 0/20 | — | 0/20 | — |
| Orientation | 18/20 | 6/18 | 0/2 | 100.0% |
| Precedence | 2/20 | 0/2 | 1/18 | 0.0% |
| Revisions | 3/20 | 2/3 | 0/17 | 100.0% |

## Calibration and selective risk

Each plot uses the same 100 states. High threshold bins can be sparse. The risk curves reuse the evaluation set to describe the ranking of predictions. They do not establish deployment error guarantees.

![Reliability diagrams](plots/schema_calibration.png)

![Risk and coverage curves](plots/schema_risk_coverage.png)

## Machine-readable results

* [Aligned scores](derived/schema_scores.csv), [condition metrics](derived/schema_conditions.csv) and [trace checks](derived/schema_audit.json)
* [Paired differences and confidence intervals](derived/schema_comparisons.csv), [individual effects](derived/schema_effects.csv), [family breakdowns](derived/schema_families.csv) and [position subsets](derived/schema_position.csv)
* [Confidence bins](derived/schema_calibration.csv), [risk curves](derived/schema_risk.csv) and [screening results](derived/schema_screen.csv)

Run `python3 phase2/schema_analysis.py` from the repository root with NumPy and Matplotlib installed. The script requires complete [raw results](raw/c/rows.jsonl) and the frozen [fixture](data/c.jsonl).
