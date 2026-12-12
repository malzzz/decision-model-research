# Clef and Clef-2 on the Mac Pro

Measured December 11, 2026 on macOS 26.6.2 with a Xeon W-3245 and two Radeon Pro Vega II Duo boards. The four 32 GB Metal devices ran the same standalone llama.cpp v1.1.1 binary with ToshLLM 0.89.0 engine patches and a local Clef-2 integration. Both checkpoints used Q8_0 GGUFs with their own trained decision heads. The original generation server is unchanged.

**Clef-2 is the better choice for these records.** It delivered 3.31 times the decision throughput and answered 7 more fields correctly. Its accuracy lead is less certain than its speed advantage. This is a small, synthetic text and JSON evaluation.

## Paired results

| Metric | Clef | Clef-2 |
|---|---:|---:|
| Correct fields | 99/120 (82.5%) | 106/120 (88.3%) |
| All three fields correct | 24/40 (60.0%) | 29/40 (72.5%) |
| Median time per record | 2.860 s | 0.837 s |
| Mean time per record | 2.805 s | 0.847 s |
| 95th percentile time | 3.114 s | 0.990 s |
| Records per second | 0.357 | 1.181 |
| Individual decisions per second | 1.07 | 3.54 |
| Effective input tokens per second | 138.1 | 457.3 |
| Incorrect among predictions at or above 90% probability | 1/61 | 8/99 |
| GPU model buffers, sum over four devices | 25.49 GiB | 34.34 GiB |
| Host-mapped model buffers | 1.26 GiB | 20.77 GiB |

Each model received the same 40 byte-identical requests, one at a time over loopback. Each had 365–406 input tokens and three typed questions. No output tokens were generated. Server logs showed no cached prompts or truncation. Times include HTTP overhead and exclude loading, three warmups and the separate repeat tests. Buffer sizes are allocations reported by llama.cpp, excluding workspaces and caches. Clef-2 keeps a large n-gram embedding table mapped on the host.

The field accuracy difference was +5.8 percentage points. A paired 95% bootstrap interval from resampling whole records was -0.8 to +12.5 points. Scenarios within a category reuse a template, so the sample provides limited evidence about other workloads.

## Where the decisions differed

| Category | Clef | Clef-2 |
|---|---:|---:|
| Support | 24/24 | 24/24 |
| Returns | 22/24 | 23/24 |
| Entailment | 23/24 | 23/24 |
| Inventory | 15/24 | 18/24 |
| Scheduling | 15/24 | 18/24 |

| Question format | Clef | Clef-2 |
|---|---:|---:|
| Four-way choice | 28/40 | 31/40 |
| Yes/no | 33/40 | 37/40 |
| Three-level score | 38/40 | 38/40 |

For inventory-04 the order requested 14 units. East had 8 units and West had 7, each with one reserved. Only 13 were available. Clef-2 assigned 97.6% probability to filling the order by combining the sites. Keep arithmetic, cutoffs and calendar overlap checks in code when correctness matters. A high predicted probability alone did not rule out mistakes.

## Independent checks

* Repeating five records reproduced 15/15 Clef and 15/15 Clef-2 decisions. For these five, jointly answering all three questions took 13.74 vs 26.42 seconds for Clef and 4.05 vs 8.62 seconds for Clef-2, compared with sending three separate requests per record.
* A separate Linux CPU run using the original [Cloudflare Clef-2](https://huggingface.co/Cloudflare/clef-2) BF16 checkpoint and Python head matched 119/120 Mac top choices. Input counts matched throughout. The median largest absolute option probability difference per field was 0.0027. The largest difference was 0.689 on scheduling-05. The BF16 run chose true for room availability after a shift and the Mac chose false, which matched the key. These results do not isolate the effects of quantization, backend or numerical precision.
* The initial [Clef](https://huggingface.co/Cloudflare/clef) pass overlapped a checksum job. Its timings are excluded. The clean run reproduced 120/120 initial field choices.

## Files

[Reproduction instructions](REPRODUCE.md) include the local launcher, input format and build provenance. [Field comparisons](results/paired.csv), [metrics](results/summary.json), [fixtures and keys](eval.jsonl), [Clef responses](results/clef.jsonl), [Clef-2 responses](results/clef-2.jsonl) and [reference outputs](reference.jsonl) are included.
