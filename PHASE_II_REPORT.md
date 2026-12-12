# Clef-2 on four Vega II GPUs

[Reproduction guide](PHASE_II_REPRODUCE.md) · [Research journal](PHASE_II_JOURNAL.md) · [Benchmark data](phase2/raw/) · [Tables](phase2/derived/) · [Phase I](REPORT.md)

**For independent short records, start with two Q8_0 servers, one per GPU pair.** This layout kept up with 2.25 arrivals/s over a 160-record trial and reproduced the four-GPU answers. If label drift is acceptable, four independent Q4_K servers reached 17.98 decisions/s in a short burst. Both latency and probability fidelity depend on the chosen operating point.

**Schema composition matters, but improvement over solo decisions is uncertain.** A complementary question got one more case right on the Mac and two more in BF16. Ordering alone flipped five of 100 Mac decisions. The largest shift from adding an unrelated question was 74.82 percentage points on the Mac and 27.90 on that case in BF16.

[Eight conclusions](#eight-conclusions) · [Schema statistics](phase2/schema_results.md) · [Exact control](phase2/exact_results.md) · [Mechanism checks](phase2/mechanism_results.md)

## Scope and controls

This is a text and JSON experiment on a 2019 Intel Mac Pro with a Xeon W-3245, two Radeon Pro Vega II Duo boards and four 32 GB Metal devices. Phase I's Q8_0 model and separate decision server were the baseline. We used a private copy of the server sources, added [instrumentation](phase2/instrument.md), and kept one complete request per model forward pass. The generation installation was unchanged. We did no training.

The unit of work is a record with one or more typed decisions. The API generates zero text tokens. Unless otherwise stated, throughput counts all requested decisions, including wrong ones. The three A observations, two B room tables, 100 C observations, ten D pilot records and 40 E records serve different purposes. D also reused all 40 E records in a longer arrival test. Their accuracies must not be pooled. Synthetic, repeated measurements on one machine cannot establish production latency guarantees or general model rankings.

**Evidence quality.** The independent encoder verified token counts, fingerprints and option spans from the wire request through one physical head input. Across [40 nonoverlapping Mac blocks](phase2/derived/blocks.json), we collected 2,833 successful post-warmup requests. The original and traced pilots gave identical answer objects, as did profile-mode controls. Repeated A observations gave identical distributions. All 2,934 successful traced requests including warmups passed the input audit. Both the traced and uninstrumented pilots explicitly rejected an overlong 698-token request with the original 512-token microbatch. [Trace audits](phase2/derived/verified.json) and [repeat comparisons](phase2/derived/stability.csv) retain the checks. Numerical comparisons use class probabilities; confidence here means the largest probability.

## Do the other questions change a decision?

**Yes, sometimes substantially.** One fixed four-way anchor was evaluated under 11 interventions per observation. Each of five families contributed 20 observations. Commitment messages were independently labeled by a blinded second assistant. The remaining keys used alternative executable derivations. [Corpus and controls](phase2/corpus_notes.md) explains what the auxiliary questions actually ask. The complementary questions suggest intermediate operations, without supplying the computed answer. Their usefulness varies by family.

The table reports changes to each anchor's probability distribution, with rotated labels mapped back to the same meanings. Movement is the largest absolute change across its four options, in percentage points. A flip includes switches between incorrect answers.

| Intervention | Flips / 100 | Median movement | Largest movement |
|---|---:|---:|---:|
| Add unrelated question to solo anchor | 3 | 1.08 | 74.82 |
| Add complementary question to solo anchor | 3 | 1.75 | 67.63 |
| Add a paraphrase of the anchor | 4 | 0.98 | 48.04 |
| Replace unrelated framing with a misleading assumption | 7 | 1.06 | 62.01 |
| Reverse question order in a complementary pair | 5 | 2.38 | 67.72 |
| Reverse insertion order of option keys | 0 | 0 | 0 |
| Rename field IDs | 5 | 0.84 | 29.36 |
| Rotate option meanings among letter IDs | 7 | 2.22 | 39.05 |
| Rephrase the solo anchor | 3 | 1.35 | 58.05 |

![Per-observation movement with markers for changed top choices](phase2/plots/schema_interference.png)

* **H1, unrelated questions.** Approximate invariance held for many examples. It failed badly in the tail. All three flips were cases where the unrelated question came first. Two turned correct decisions into errors. A small median cannot bound the worst case.
* **H2, facilitation.** Complementary questions beat the unrelated control on average. Most gains restored answers already correct in isolation. The data do not establish a systematic advantage over asking the anchor alone.
* **H3, interference.** Adding a misleading premise produced seven changes relative to neutral framing, including three corrections and one regression. A paraphrase also changed answers. There is no consistent direction of harm. The larger nested schemas shifted one anchor by as much as 13.84 points without flipping any of the three anchors.
* **H4, position.** Reversing the two questions or changing field IDs moved decisions at exactly matched token counts. Reversing JSON choice insertion order was a successful negative control because the server sorts keys. Moving the option meanings changes both letter associations and position. Six of those seven flips came from the orientation family. Pure answer-position sensitivity remains unresolved.

### Was the complementary question useful?

| Schema | Mac correct / 100 | Original BF16 correct / 100 | Mac Brier | BF16 Brier | Mac NLL | BF16 NLL |
|---|---:|---:|---:|---:|---:|---:|
| C0 solo | 73 | 72 | 0.354 | 0.372 | 0.682 | 0.712 |
| C2 complementary | 74 | 74 | 0.328 | 0.334 | 0.617 | 0.625 |
| C3 unrelated | 71 | 70 | 0.364 | 0.357 | 0.673 | 0.667 |
| C3T unrelated, exact length and anchor spans | 70 | 70 | 0.364 | 0.354 | 0.674 | 0.663 |

In the primary Mac C3→C2 comparison, three answers improved, none regressed, and three changed between wrong choices. The paired accuracy difference was +3 points (95% observation bootstrap 0 to +7, exact two-sided McNemar p = 0.25). Brier changed by −0.035 [−0.081, +0.003] and NLL by −0.056 [−0.140, +0.013]. Two of those three improvements were restores. Only revisions-03 improved over solo. Removing the two largest shifts reduced the estimated Brier gain to 0.010. The 100 observations offer limited precision, particularly within families.

The [post hoc C3T control](phase2/exact_results.md) changes only the wording of the unrelated stamp question to match the absolute offsets of C2's anchor and its options. All 29 duplicate requests reproduced their answers. For C3T→C2, both implementations gained four correct and lost none (bootstrap +1 to +8 points, exact p = 0.125). With four discordant accuracy pairs, the bootstrap interval is fragile. Only ballots-01 and revisions-03 improved on both implementations. Both loss intervals include zero in this comparison. The [BF16 panel](phase2/derived/panel_comparisons.csv) is a second implementation on the same inputs, not an independent sample of observations.

Relative to solo, the BF16 Brier and NLL gains for C2 were clearer than the accuracy gain (−0.038 and −0.087, with pointwise intervals excluding zero), but the Mac loss intervals include zero. This is worth a preregistered replication across more families. All intervals use 20,000 paired draws by observation. Multiple exploratory comparisons and common templates make isolated positive findings less decisive.

### Why did some judgments move?

The causal backbone sees a changed prefix when the anchor is second. Even with the anchor first, the joint head sees auxiliary tokens through evidence attention, the global terminal representation and direct field self-attention. The original BF16 scheduling example assigned 11% to the correct answer alone, 80% second and 10% first. Blocking direct attention to the other fields left the second-position probability at 79%. Thus direct field links were unnecessary for this large flip. They can still matter near ties.

![Counterfactual BF16 probes](phase2/plots/mechanism.png)

Across 31 selected two-field probes, masking direct links moved probabilities by a median 0.58 points and changed two winners. All 15 equal-length BF16 comparisons with common observations had identical state representations. Five of 31 comparisons against solo did show state differences when length changed. Precision, routing and shape effects remain plausible. In precedence-06, unrelated text moved the Mac answer by 74.82 points and changed the winner; BF16 moved 27.90 points without changing the winner. Avoid attributing every large shift to attention between questions. See [interventions and distances](phase2/mechanism_results.md) and [per-probe results](phase2/derived/mechanism.csv).

### Can we screen or mitigate it?

A solo maximum probability below 0.90 flagged 39 observations and caught 10 of 11 with any C1–C5 flip. In the designated 50-case check subset it caught all three, while flagging 17 cases. It missed one highly confident chronology failure overall. A low-confidence flag is useful for triage. It cannot certify stability. Averaging both question orders cost two correct decisions versus C2 on this sample and doubled calls.

Keep IDs and option mappings stable, compare new schemas against solo and unrelated controls, and review disagreements on consequential fields. Use deterministic code for constraints and arithmetic. Tune abstention thresholds on a separate workload before using probabilities operationally. [Calibration plots](phase2/plots/schema_calibration.png), [risk–coverage curves](phase2/plots/schema_risk_coverage.png), and [the detailed schema analysis](phase2/schema_results.md) include all interventions, transitions, family sensitivities and divergences.

## How much does another question cost?

The experiment used nested binary questions on three tables, repeated three times with randomized request order. The common framing took 54 tokens, the mean state took 137.3, and the rest was schema. Each point has nine timings but only three distinct records. Nearest-rank p95 and p99 are both the maximum of nine.

| Questions | Mean schema tokens | Mean input tokens | Median ms | Mean ms | p95 / p99 ms | Records/s | Decisions/s | Input tokens/s | Added ms per field¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68 | 259 | 668 | 669 | 703 | 1.49 | 1.49 | 387 | — |
| 2 | 129 | 321 | 770 | 769 | 901 | 1.30 | 2.60 | 417 | 100 |
| 4 | 252 | 443 | 927 | 949 | 1,051 | 1.05 | 4.21 | 467 | 90 |
| 8 | 497 | 688 | 1,208 | 1,223 | 1,292 | 0.82 | 6.54 | 563 | 68 |
| 16 | 972 | 1,163 | 1,893 | 1,919 | 2,015 | 0.52 | 8.34 | 606 | 87 |
| 32 | 1,927 | 2,118 | 3,566 | 3,582 | 3,859 | 0.28 | 8.93 | 591 | 104 |
| 64 | 3,873 | 4,065 | 7,558 | 7,518 | 7,961 | 0.13 | 8.51 | 541 | 123 |

¹ Difference in **mean** latency divided by the number of questions added since the previous row. Each additional binary question cost about 59–61 prompt tokens in this schema.

![Question-count scaling](phase2/plots/question_count.png)

**16–32 questions** gave the best observed tradeoff on this grid. Sixteen delivered 93% of peak decision throughput at about half the latency of 32. A 65-field probe also succeeded in one call. That establishes a lower bound on local support, not an API ceiling. No cross-request batching was enabled.

At matched total lengths per observation (4,036–4,119 tokens), median times for 1, 8, 32 and 64 questions were 7.57, 7.66, 7.64 and 7.25 seconds. Repeated filler changes routing and content, so treat these as shape controls. The lack of a rising field-count cost at fixed length is consistent with the head's padding policy. Most of the growing-schema cost came from processing additional tokens.

The original 64-field profile used 7.23 s through the backbone mixer, 0.604 s through the decision head and 0.011 s in the tail. Encoding took 6.44 ms, answer assembly and ordinary serialization together 0.31 ms, and final synchronization 0.007 ms. The callback inserts barriers; device transfers and waits inside those intervals are included. A short final wait cannot prove low transfer cost. At fixed 4,352-token capacity the sampled high-water marks across the question-count block were 47.82 GiB of device-wide video memory and 38.29 GiB server RSS. See [timings, samples and resource estimates by size](phase2/derived/question_count.csv) and [anchor distributions](phase2/derived/anchors.csv).

## Context length, evidence and memory

The experiment reached **16,384 actual encoded tokens**. The largest one-question inputs had 16,266 state tokens and 64 schema tokens plus framing. With 32 fields at that length, 14,482 tokens went to the state, 1,848 to the schema and 54 to framing. Each feasible cell contains 12 requests across two source tables, two kinds of additional information and three evidence positions. Each cell below gives median seconds and correct fields. A dash means the fixed schema and table could not fit.

| Input tokens | 1 question | 8 questions | 32 questions | Peak GPU GiB¹ | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|
| 512 | 0.99 s · 11/12 | — | — | 37.0 | 35.0 |
| 1,024 | 1.69 s · 11/12 | 1.70 s · 90/96 | — | 38.1 | 35.0 |
| 2,048 | 3.46 s · 9/12 | 3.42 s · 91/96 | 3.42 s · 358/384 | 40.3 | 35.3 |
| 4,096 | 7.64 s · 11/12 | 7.68 s · 91/96 | 7.61 s · 374/384 | 46.8 | 35.8 |
| 8,192² | 15.76 s · 10/12 | 15.82 s · 84/96 | 15.76 s · 368/384 | 52.6 | 36.1 |
| 16,384² | 42.53 s · 10/12 | 42.57 s · 88/96 | 42.13 s · 372/384 | 71.8 | 37.5 |

¹ Simultaneous device-wide samples summed across the four GPUs. RSS includes mapped pages and can overlap GPU storage. Do not add the two columns. These are high-water observations, not allocator guarantees.

² The long runs used bounded head padding and forced Flash prefill. The path differs across the 4K to 8K boundary.

![Latency, input throughput and decision quality](phase2/plots/length.png)

**Quality and cost moved differently.** At 32 fields the highest measured rate was 9.32 decisions/s at 2,048 tokens. At 16K it was 0.76. Correctness did not decline monotonically with length. At 16K, even 372/384 correct fields meant only 3/12 completely correct 32-field records. Thirty-two questions include easier lookups alongside harder calculations, so comparing their accuracy with a single arithmetic question is not an estimate of facilitation. The [per-record data](phase2/derived/context_records.csv) and [position breakdown](phase2/derived/context_position.csv) show the underlying variation.

Corroborating background repeated facts about the four rooms. Noise described other rooms. In the 16K single-question trials, four of six corroborating cases and six of six noise cases were correct. With 32 fields this reversed to 188/192 and 184/192. Placement of the full table also moved outcomes, but repeating individual facts elsewhere makes the corroborating condition a weak test of uniquely located evidence. Two underlying states are too few to claim noise helps or that the model reliably retrieves arbitrary 16K content.

### Why the longer runs needed changes

The encoder and head must see all tokens together. Increasing only context size cannot satisfy this. We raised the physical microbatch and batch with the context and disabled prefix reuse, context shift and cross-request batching. The original head pads a T-token prompt to about T/2 question rows and T option rows. Its explicit evidence attention scores alone need almost 4 GiB at 8K, exceeding the measured 3.5 GiB maximum single Metal buffer.

A separate [lab patch](phase2/bounded.patch) limits padded rows to 96 questions and 192 options. It preserves all tokens and explicitly rejects schemas beyond its own limit. The 19 common validation prompts gave identical probabilities on 291 decisions through 4K. In the separate synchronization-enabled probe, 192 decisions through 65 questions had zero flips and a maximum deviation of 0.0000321. Matched median latency fell 5.7% across the twelve 4K bridge prompts. The 64-field head interval went from 604 to 146 ms in one profiled comparison. This intervention is useful for capacity. Most time still goes to the backbone.

At 16K the [default memory estimator](phase2/raw/fit.txt) projected 35,777 MiB for model, context and workspace on GPU 0. [Disabling decomposed AMD prefill](phase2/raw/fit-flash.txt) lowered it to 19,393 MiB. We avoided dispatching the over-budget plan. Four matched 8K probes went from 19.94 to 16.15 seconds on average and 74.2 to 53.3 GiB sampled aggregate VRAM. Each path got 65/66 right. **Two fields changed in opposite directions.** On the selected record with the largest deviation, BF16 and the forced Flash path agreed on 32/32 labels. The default path agreed with BF16 on 30/32. All three got 31/32 correct. This is a single diagnostic, not a general accuracy ranking. See [the comparison](phase2/derived/flash_check.csv).

## Which GPU layout worked best?

For these short three-field inputs, **one GPU pair had the lowest single-client latency, and two independent pairs delivered the most aggregate throughput**. The Mac exposes four GPUs with two bridged peer groups. Each replicated server handled its own prompts and model instance, using devices 0–1 or 2–3. No decoder or question spans were shared between clients.

| Layout | Median HTTP latency, one client | Decisions/s, one client | Decisions/s, offered load¹ | p95 from scheduled arrival¹ | Sampled GPU peak¹ |
|---|---:|---:|---:|---:|---:|
| One GPU with CPU offload | 4.52 s | 0.66 | — | — | 20.1 GiB² |
| One server, two GPUs | 0.78 s | 3.74 | 3.77 | 15.44 s | 36.5 GiB |
| One server, four GPUs | 0.83 s | 3.53 | 3.59 | 16.91 s | 37.0 GiB |
| Two independent pairs | — | — | 7.28 | 1.18 s | 71.6 GiB |

¹ Two clients, the same 40 requests scheduled at 2.5 records/s. Throughput includes draining the queue. The one-client runs used the same ten records twice on each full deployment. Peak values sum simultaneous video memory counters across all four devices. Two processes can double-count CPU mappings in summed RSS.

² One pass on the same ten records with 22/41 layers on the GPU. The full 34.34 GiB of GPU-targeted model buffers alone would exceed one device. CPU offload preserved the top choices but shifted one probability by 10.3 points. It was too slow to pursue under load.

![Deployment comparison](phase2/plots/topology.png)

A longer test reversed the deployment order and replayed 160 records at 2.25 records/s. Two replicas finished in 71.42 seconds, 6.72 decisions/s including drain. Median scheduled latency was 0.79 s and p95 was 0.86 s. The four-device server finished in 131.13 seconds, 3.66 decisions/s. Median scheduled latency rose to 30.91 s and p95 to 57.42 s. The issue was queue growth. The four-device server's median HTTP latency was only 1.63 s because the client had already waited to submit late requests. All 480 distributions matched between configurations.

![Scheduled response time and queue drain](phase2/plots/sustained.png)

**What limits performance?** On the short offered-load run, sampled mean utilization across four devices was 16.1% for the four-device server versus 32.9% for two replicas. During the longer trial, two or more GPU counters reached 50% in the same sample on 58/172 replica samples and 0/323 single-server samples. The [IORegistry counters](phase2/derived/utilization.csv) are coarse, device-wide observations. They do not measure individual kernel occupancy. With one four-GPU server, the median time waiting outside the measured decode and final sync in the server loop increased from under 1 ms for one client to about 811 ms for two. The replicas kept it under 1 ms. Together these observations support a scheduling and sequential layer-execution bottleneck at this offered load.

Turning off n-gram page prefetch changed four-GPU mean latency from 849.5 to 849.2 ms on this warm workload. That does not measure cold page faults or the underlying n-gram lookup cost. The two-GPU improvement is consistent with fewer layer boundaries, but these measurements cannot assign the difference to synchronization versus copies or compute. No validated bandwidth counter was available. Nor do the short-input replica tests establish that the long-context workspace fits two GPUs per replica.

The current head assumes a single sequence, one terminal summary, and common evidence and field-attention masks. Cross-request batching would require per-sequence span ownership, masking, terminal rows and isolation tests. It was deliberately left disabled. See [topology measurements](phase2/derived/topology.csv), [scheduled arrivals](phase2/derived/arrivals.csv) and [the prefetch control](phase2/derived/prefetch.csv).

## Which precision preserves usable probabilities?

All five Mac configurations use the same instrumented four-GPU binary. The field labels come from the Phase I keys; the [pinned BF16 reference](reference.jsonl) supplies a separate numerical comparator. Each model ran two measured passes of 40 records. Only the first counts for accuracy. All repeats reproduced every probability. E1 also reproduced the Phase I answers exactly. E0 ran on Linux CPU and is excluded from Mac performance comparisons.

| Backbone / head¹ | Correct / 120 | Same winner as BF16 | Brier | NLL | Median ms | Decisions/s | GPU model GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 BF16 / BF16 | 105 | 120 | 0.2024 | 0.3999 | — | — | — |
| E1 Q8 / mixed | 106 | 119 | 0.1971 | 0.4069 | 825 | 3.61 | 34.34 |
| E2 Q8 / F32 | 106 | 119 | 0.1971 | 0.4070 | 824 | 3.64 | 34.64 |
| E3 Q6_K / F32 | 103 | 116 | 0.1928 | 0.3972 | 812 | 3.69 | 26.97 |
| E4 Q4_K / F32 | 103 | 113 | 0.2431 | 0.5156 | 625 | 4.78 | 18.81 |
| E5 Q4_K / mixed | 103 | 113 | 0.2431 | 0.5155 | 621 | 4.82 | 18.51 |

¹ [Conversion details and hashes](phase2/precision.md). The 554 eligible backbone matrices use uniform K blocks in E3–E5. This is not a Q4_K_M test. All Mac variants retain Q8_0 for the token, lexical and n-gram tables. The mixed head includes 59 Q8_0 tensors. F32 storage preserves the original BF16 values without promising F32 kernel arithmetic. E0 comparisons include software and hardware differences.

![Accuracy, fidelity and cost](phase2/plots/fidelity.png)

The next table uses each field's maximum absolute option probability change, in percentage points. Jensen–Shannon divergence (JS) is averaged across fields in nats. The high-confidence disagreement denominator counts fields where **either** implementation assigned at least 90% to its top choice. The threshold-crossing column counts changes to whether a field would be accepted at that threshold, regardless of its label.

| Model | Median | p95 | Worst | Mean JS | Above 10 pp | High-confidence disagreements | Threshold crossings |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 0.267 | 12.35 | 68.86 | 0.00474 | 9 | 1/102 | 7 |
| E2 | 0.266 | 12.35 | 68.86 | 0.00474 | 9 | 1/103 | 8 |
| E3 | 0.277 | 15.29 | 65.07 | 0.00491 | 8 | 1/102 | 9 |
| E4 | 0.819 | 33.76 | 95.65 | 0.02512 | 18 | 4/102 | 9 |
| E5 | 0.822 | 33.75 | 95.65 | 0.02512 | 18 | 4/102 | 9 |

* **Head precision.** Keeping all head weights in F32 cost 305.5 MiB. On identical Q8 backbones the maximum direct change was 0.018 percentage points. On identical Q4_K backbones it was 0.022 points. No winners flipped in either pair. The Q8 comparison still moved a single field across the 90% cutoff. Keeping more head precision did not address the large outliers.
* **Backbone precision.** On this suite, Q6_K saved 7.67 GiB of GPU model buffers relative to E2 with little change in speed and four disagreements versus BF16. Q4_K increased throughput about 32% relative to E2 but made larger probability errors. The Q4_K and Q6_K F32-head models scored 103/120 each yet differed on seven winners. For returns-06, BF16 assigned 99.5% to the correct decline action; E4 assigned it 5.5% and chose refund. The Brier and NLL point estimates favor E3 over E4, although paired bootstrap intervals for these differences include zero.
* **Tolerance.** For an illustrative requirement of at least 99% top-choice agreement on these 120 fields, only the two Q8 settings cleared it. Under a requirement that every field remain within 10 points of the original probabilities, none did. These are examples, not universal limits. For a confidence-gated workflow, validate the actual acceptance boundary and the cost of individual mistakes. A label match can hide a large probability shift and the reference can itself be wrong.

[Performance and memory](phase2/derived/fidelity.csv) · [Direct contrasts and paired intervals](phase2/derived/fidelity_pairs.csv) · [Family and field slices](phase2/derived/fidelity_slices.csv) · [Largest discrepancies](phase2/derived/fidelity_worst.csv)

## A faster layout if the model fits on one device

The measured E3 and E4 buffers made one more test practical. Both variants fit on a single 32 GB GPU at the short setting. With 41/41 layers offloaded, median latency on one device was **720 ms for Q6_K** and **575 ms for Q4_K**, compared with 812 and 625 ms on four devices. Replaying each set of 80 requests gave the same distributions under the two placements. The large n-gram table remains host-mapped. This is a different computation from the one-GPU Q8 test with CPU layer offload.

We then offered the same 80 three-field records at 6.5 arrivals/s with four clients. The higher load is intentional. Every system fell behind at this rate. The fastest completed the burst in 13.35 s. These rates include queue drain and measure a short burst, not an endurance run.

| System | Records/s | Decisions/s | Scheduled p95 | GPU peak | Top labels changed vs same weights at one client |
|---|---:|---:|---:|---:|---:|
| E1 Q8, two pairs | 2.51 | 7.53 | 18.93 s | 71.6 GiB | 0/240 |
| E3 Q6_K, four singles | 4.49 | 13.48 | 5.58 s | 111.0 GiB | 0/240 |
| E4 Q4_K, four singles | 5.99 | 17.98 | 1.35 s | 78.4 GiB | 0/240 |

![Short high-rate capacity check](phase2/plots/high_load.png)

The comparison changes both replication and precision. The additional capacity comes largely from fitting independent model copies. Q6 left as little as 2.21 GiB free on one device. Do not assume the same layout will fit a larger microbatch or background graphics workload. [One-device comparisons](phase2/derived/placement.csv) and [high-rate measurements](phase2/derived/high_load.csv) include per-channel counters and RSS. No inference worker remained running at completion.

## Eight conclusions

1. **Throughput envelope.** For short records with three decisions, two Q8 replicas kept up with 2.25 records/s over 160 requests. Peak measured burst throughput was 17.98 decisions/s on four Q4 replicas. A single 16K request took roughly 42 s. These are different operating regimes.
2. **Marginal cost.** On the nested binary schemas, about 68–123 ms per additional field across adjacent size intervals. At equal total length latency barely changed. Start around 16 fields for lower latency or 32 for more decisions/s, then profile the actual schema.
3. **Conditionality.** Yes. Changes in text, ordering and labels shifted probabilities and sometimes changed decisions. Differences concentrated in a minority of observations. Pure JSON insertion order was canonicalized away.
4. **Facilitation.** The strongest evidence is for specific recoveries and improved probability scores. Accuracy versus solo improved by only one Mac case and two BF16 cases. The unrelated control sometimes made the task harder. Systematic facilitation remains unproven.
5. **Prediction and mitigation.** Low solo confidence identified most unstable cases on this corpus. Keep field names and ordering stable, test counterfactual variants, and review large disagreements. Neither confidence screening nor order averaging guaranteed improvement.
6. **Topology.** For Q8, use two GPUs per server and one replica per pair when processing independent observations. For lower precisions, one model per GPU gave the best observed short-record capacity. Verify spare memory before increasing the context.
7. **Precision.** Retain Q8 mixed for fidelity-sensitive decisions. Q6 is a candidate when memory limits replication and the application can tolerate measured deviations. Q4 was fastest but had larger outliers. No tested configuration preserved every field within ten probability points of BF16.
8. **Next research.** Replicate the exact-position effect on new observations, measure confidence calibration under deployment-specific loss, and run a long soak at controlled arrivals below capacity. The replicated topology, raw-token cost and occasional schema sensitivity justify that work. A continuous operating guarantee, general schema recipe or causal account of every numerical discrepancy would require new evidence.
