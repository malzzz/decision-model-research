# Where did the answer change?

These are small diagnostic interventions with the original BF16 reference. They test pathways under a fixed observation. They do not estimate how frequently a flip will occur in a new deployment.

![BF16 mechanism probes](plots/mechanism.png)

## Did the same cases flip on BF16?

In addition to the [large shifts and seeded controls](derived/selection.json), the second pass examined every Mac flip in three comparisons. These contrasts overlap. A retained flip means only that the top answer changed under both implementations. Matching the same transition is a stricter test.

| Contrast | Mac flips | BF16 also flipped | Same before and after labels |
|---|---:|---:|---:|
| Solo to unrelated | 3 | 2 | 2 |
| Unrelated to complementary | 6 | 5 | 5 |
| Complementary to reversed | 5 | 3 | 2 |

Across 50 distinct diagnostic inputs including the Phase I scheduling example, 42 top labels agreed. This deliberately selected sample includes borderline cases, unusually large shifts and controls. It should not be compared directly with Phase I's 119/120 representative field agreement. Each compared input had the same token fingerprint. Repeated BF16 inputs gave identical logits.

## Tracing three examples

* **Scheduling.** Moving a 10:15–10:30 request 15 minutes later makes Blue available, because its booking ends at 10:16. The correct answer is yes. Mac P(yes) went from 0.154 alone to 0.839 when the binary question appeared second. Putting it first reduced the probability to 0.169. BF16 values were 0.110, 0.802 and 0.103. Masking the other fields in the second-position anchor's four self-attention layers left P(yes) at 0.792. Removing the other field metadata while keeping all token memory gave the same value. Replacing the final hidden row with the solo row then reduced it to 0.604. The terminal pathway matters in this intervention, and the remaining contextual effect is still large.
* **Costume log (revisions-03).** The last approved fabric is linen. Later proposals and reference images do not supersede approval. BF16 P(linen) was 0.008 alone, 0.374 when the complementary question preceded the anchor, and 0.012 after reversal. The correct answer won only in the second position. Masking direct field links there yielded 0.385. The Mac and BF16 agree about the direction of the correctness change, although the probabilities and some wrong labels differ.
* **Chronology (precedence-06).** The Mac assigned 0.971 to the correct answer alone and 0.223 with an unrelated question. BF16 changed from 0.951 to 0.672. The distribution moved in both implementations. Only the Mac crossed the decision boundary.

## Interpreting the pathways

The Qwen4 backbone is causal. An earlier auxiliary field changes the anchor's preceding tokens and position. A later auxiliary can still change the global terminal vector, the memory attended by the options and the direct cross-field computation. The [mask and architecture notes](instrument.md) distinguish these paths.

* All 15 distinct equal-length pairs compared within the BF16 runs had identical state-token representations. Relative to solo, state rows were bit-identical on 26/31 selected two-field inputs. The five exceptions were voting cases. Their maximum relative L2 difference was 0.083 despite identical state token IDs. Changing the computation shape can change finite-precision execution and expert routing. No causal access to future tokens was established.
* Median relative L2 changes versus solo were 0.428 for the anchor's mean instruction representation, 0.870 for the final token and 0.294 for the final head field. The representations have different widths and functions. These distances are descriptive, not additive shares of an effect.
* With the backbone and memory fixed, blocking direct auxiliary keys moved the anchor probabilities by a median 0.58 percentage points and a maximum 3.53 points across the 31 two-field probes. Two winners changed. The permissive mask control moved any probability by at most 0.006 points. The direct-link mask and removing auxiliary metadata with all token memory intact gave the same probabilities.
* These interventions rule out direct field self-attention as a necessary explanation for the two large, replicated correctness reversals above. They do not isolate position from the preceding words. Replacing the terminal row also changes the final memory row. Backbone context, the head's access to token memory, the terminal prior and precision can all contribute.

[Per-probe summary](derived/mechanism.csv) · [Stage distances](derived/stage_distances.csv) · [Transition checks](derived/flip_reference.csv) · [Full logits and interventions](raw/localization.jsonl) · [All flip probes](raw/check_flips.jsonl)
