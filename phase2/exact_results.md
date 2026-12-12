# Exact length and anchor placement control

This exploratory check follows the [primary analysis](schema_results.md). C2 adds a proposed intermediate question. C3 adds an unrelated question about an archive stamp. C3T rewords only that stamp question to match C2 in total encoded length. The stamp, answer meanings, question order and observation remain fixed. The [control generator](exact_control.py) selects by token count, without optimizing against accuracy.

All 100 C3T requests matched their C2 counterparts in prefix, state, schema and suffix lengths, state fingerprint, anchor instruction and all four anchor option spans. Each reached the decision head in one pass with its complete token fingerprint. The two runs used the same binary digest.

Of the 100 C3T runs, 29 repeated the original C3 body and token IDs exactly. Of those, 29 reproduced both full answer objects. This is a repeatability check. Only 71 requests had altered wording. The full sample includes each observation once, so the changed-only subset is a sensitivity check on the same evidence.

## Anchor performance

| Schema | Correct / 100 | Brier | NLL, nats |
|---|---:|---:|---:|
| C0 | 73 | 0.354 | 0.682 |
| C2 | 74 | 0.328 | 0.617 |
| C3 | 71 | 0.364 | 0.673 |
| C3T | 70 | 0.364 | 0.674 |

## Paired differences

Arrows indicate the direction of change. W→R and R→W count corrections and regressions. Other flips switch between two wrong choices. Positive loss differences indicate worse predictions. Intervals use 20,000 paired bootstrap draws of whole observations. Zero event counts can give degenerate intervals. The changed-only subset is selected by the original length difference and has a different mix of tasks.

| Comparison | Subset | n | Flips | W→R | R→W | Δ accuracy, pp [95% CI] | Δ Brier [95% CI] | Δ NLL [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C3T → C2 | all | 100 | 7 | 4 | 0 | 4.0 [1.0, 8.0] | -0.035 [-0.082, 0.003] | -0.056 [-0.147, 0.015] |
| C3T → C2 | changed | 71 | 3 | 3 | 0 | 4.2 [0.0, 9.9] | -0.021 [-0.077, 0.019] | -0.040 [-0.155, 0.038] |
| C3T → C2 | identical | 29 | 4 | 1 | 0 | 3.4 [0.0, 10.3] | -0.071 [-0.170, 0.008] | -0.096 [-0.251, 0.034] |
| C3T → C2 | anchor first | 50 | 3 | 1 | 0 | 2.0 [0.0, 6.0] | 0.001 [-0.012, 0.013] | -0.005 [-0.046, 0.032] |
| C3T → C2 | anchor last | 50 | 4 | 3 | 0 | 6.0 [0.0, 14.0] | -0.071 [-0.163, 0.004] | -0.108 [-0.284, 0.027] |
| C3 → C3T | all | 100 | 1 | 0 | 1 | -1.0 [-3.0, 0.0] | 0.000 [-0.003, 0.004] | 0.001 [-0.006, 0.009] |
| C3 → C3T | changed | 71 | 1 | 0 | 1 | -1.4 [-4.2, 0.0] | 0.000 [-0.004, 0.005] | 0.001 [-0.008, 0.013] |
| C3 → C3T | identical | 29 | 0 | 0 | 0 | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| C3 → C3T | anchor first | 50 | 1 | 0 | 1 | -2.0 [-6.0, 0.0] | -0.001 [-0.004, 0.001] | -0.002 [-0.005, 0.001] |
| C3 → C3T | anchor last | 50 | 0 | 0 | 0 | 0.0 [0.0, 0.0] | 0.002 [-0.004, 0.008] | 0.003 [-0.010, 0.020] |
| C3 → C2 | all | 100 | 6 | 3 | 0 | 3.0 [0.0, 7.0] | -0.035 [-0.081, 0.003] | -0.056 [-0.140, 0.013] |
| C0 → C3T | all | 100 | 4 | 0 | 3 | -3.0 [-7.0, 0.0] | 0.009 [-0.022, 0.043] | -0.009 [-0.063, 0.048] |

## Individual cases

The examples below include all top-choice flips and the largest absolute option probability shift for each main contrast. Probabilities refer to the gold answer.

### C3T → C2

Median largest per-option change was 1.90 pp and the maximum was 73.42 pp. Mean Jensen–Shannon divergence was 0.01092 nats.

| Observation | Position | Original C3 repeated | Top choice | Key | Gold probability | Maximum shift, pp |
|---|---:|---|---|---|---:|---:|
| precedence-06 | 2 | yes | B → D | D | 0.223 → 0.957 | 73.42 |
| revisions-03 | 2 | no | C → D | D | 0.027 → 0.685 | 66.89 |
| orientation-13 | 2 | yes | B → A | D | 0.099 → 0.153 | 16.11 |
| ballots-01 | 2 | no | B → A | A | 0.413 → 0.521 | 10.74 |
| orientation-12 | 1 | yes | D → B | A | 0.133 → 0.128 | 9.88 |
| revisions-10 | 1 | no | A → C | C | 0.403 → 0.482 | 7.87 |
| orientation-08 | 1 | yes | B → D | A | 0.043 → 0.029 | 4.87 |

### C3 → C3T

Median largest per-option change was 0.09 pp and the maximum was 4.80 pp. Mean Jensen–Shannon divergence was 0.00011 nats.

| Observation | Position | Original C3 repeated | Top choice | Key | Gold probability | Maximum shift, pp |
|---|---:|---|---|---|---:|---:|
| revisions-03 | 2 | no | C → C | D | 0.036 → 0.027 | 4.80 |
| revisions-10 | 1 | no | C → A | C | 0.407 → 0.403 | 0.52 |

Matching removes the gross length and anchor-offset difference. Changing the auxiliary text can still affect its contextual representations, the terminal state and joint scoring. C3 → C3T changes both wording and length on the 71 amended requests. The same observations appear in the primary experiment, so this follow-up provides no independent replication.

Run `python3 phase2/exact_analysis.py` from the repository root.

[Fixture](data/exact.jsonl) · [Mac responses](raw/exact/rows.jsonl) · [Audit](derived/exact_audit.json) · [Anchor spans and probabilities](derived/exact_scores.csv) · [Paired effects](derived/exact_effects.csv) · [Subsets and intervals](derived/exact_comparisons.csv)
