# Decision Model Research

Can a decision model use the structure of a question schema to guide computation without generating an explanation? This repository studies that question with [Cloudflare Clef](https://huggingface.co/Cloudflare/clef) and [Clef-2](https://huggingface.co/Cloudflare/clef-2), which score typed choices through a joint decision head rather than autoregressive output.

The experiments cover model accuracy and throughput, schema interference, question and context scaling, GPU placement, quantization fidelity, and computational prerequisites. They include executable fixtures, raw probability distributions, analysis code, figures, preregistrations, and reproduction instructions. Model weights and compiled binaries are not included.

## Research timeline

### Phase I — Clef versus Clef-2

Forty synthetic text and JSON records, each with three questions, were evaluated at Q8_0 through the same patched llama.cpp v1.1.1 build on four Radeon Pro Vega II GPUs.

| Metric | Clef | Clef-2 |
| --- | ---: | ---: |
| Correct decisions | 99/120 | 106/120 |
| Records with all three answers correct | 24/40 | 29/40 |
| Median latency per record | 2.860 s | 0.837 s |
| Decisions per second | 1.07 | 3.54 |

Clef-2 delivered **3.31× the decision throughput** in this single-client test. Its observed accuracy lead was 5.8 percentage points, but the paired 95% bootstrap interval of −0.8 to +12.5 points leaves the accuracy ranking uncertain. High confidence did not rule out errors.

[Phase I report](REPORT.md) · [Field comparisons](results/paired.csv) · [Reproduction guide](REPRODUCE.md)

### Phase II — Scaling and schema sensitivity

Phase II collected **2,833 successful measured requests across 40 experimental blocks**. The main findings are:

- Question order, option meaning, and unrelated questions can change a fixed anchor judgment. Complementary questions scored 74/100 versus 71/100 for unrelated controls and 73/100 solo, too few observations to establish a general facilitation benefit.
- Sixteen to thirty-two questions gave the best observed latency–throughput tradeoff on the tested grid. A 65-question probe succeeded in one local call; this is not a universal API limit.
- An isolated bounded-padding implementation preserved complete, unsplit inference through 16,384 tokens and matched all 291 tested decision distributions in unprofiled validation.
- Two independent Q8_0 replicas, one per GPU pair, outperformed four-way layer splitting for short decision workloads. Lower-precision independent replicas were faster still, with different probability-fidelity tradeoffs.
- Backbone precision affected outcomes much more than preserving the entire decision head in FP32.

[Phase II report](PHASE_II_REPORT.md) · [Schema analysis](phase2/schema_results.md) · [Mechanism probes](phase2/mechanism_results.md) · [Reproduction guide](PHASE_II_REPRODUCE.md)

### Phase III-A — Frozen computational corpus

Version 1.0.0 contains **1,200 primary observations from 60 reviewed procedural designs** across six reasoning families, plus 240 counterfactual twins and 200 identifier-renaming controls. It defines 47,726 ordered primary schema variants with exact token-length and anchor-span checks.

The corpus separates 480 development observations, 480 new instances, and 240 observations from entirely held-out designs. Two independent implementations agreed on all 22,006 computed node answers in the released primary and supplemental cases. Qwen4 proposed the environments; Astra integrated and repaired them and wrote independent validators. This shared Qwen4 lineage limits claims of independence from Clef-2's backbone.

Corpus construction alone provides no evidence of model accuracy or facilitation. Treat the frozen data and split assignments as immutable; changed tasks require a new version.

[Corpus report](PHASE_III_A_REPORT.md) · [Corpus card](PHASE_III_A_CORPUS_CARD.md) · [Generator index](phase3/INDEX.md) · [Canonical data](phase3/canonical/) · [Reproduction guide](PHASE_III_A_REPRODUCE.md)

### Phase III-B — Preregistered prerequisite experiment

The completed report and final derived results are on the [`phase-iii-b-clef2`](https://github.com/malzzz/decision-model-research/tree/phase-iii-b-clef2) branch. The default branch currently contains the preregistration and locked analysis, but not the final report commit.

On 720 held-out observations, the primary S1-versus-S5 comparison asked whether an immediate computational prerequisite helps an anchor judgment more than an independent computation of the same type. The mean NLL advantage was **+0.0175 nats**, with a 95% design-aware interval of **−0.0143 to +0.0502**. This crosses zero and extends beyond the preregistered ±0.020-nat equivalence band, so it establishes **neither superiority nor practical equivalence**.

Both joint schemas reduced NLL relative to solo after multiplicity adjustment, without a material accuracy improvement. Asking for all intermediates produced the largest supported NLL gain over solo, but its advantage over an equally large unrelated schema remained uncertain. Calibration is a major limitation: 94 of 200 prerequisite-schema judgments made at ≥90% confidence were wrong.

[Final Phase III-B report](https://github.com/malzzz/decision-model-research/blob/phase-iii-b-clef2/PHASE_III_B_REPORT.md) · [Preregistration](PHASE_III_B_PREREGISTRATION.md) · [Final reproduction guide](https://github.com/malzzz/decision-model-research/blob/phase-iii-b-clef2/PHASE_III_B_REPRODUCE.md) · [Final derived tables](https://github.com/malzzz/decision-model-research/tree/phase-iii-b-clef2/phase3b/derived)

## Verify the saved results

Phase I analysis can be regenerated on CPU with Python 3.11 or later. The saved responses are sufficient; no model download or inference is needed.

```bash
python3 analyze.py
python3 report.py
git diff --exit-code -- REPORT.md results/paired.csv results/summary.json
```

For the complete Phase III-B offline replay, use the final branch and the Python, NumPy, and Matplotlib versions named in its reproduction guide:

```bash
git switch phase-iii-b-clef2
bash phase3b/reproduce.sh
```

That script verifies the Phase II, Phase III-A, and Phase III-B checksums, runs 29 pipeline and analysis tests, audits the saved responses, and rebuilds the derived tables and plots. Repeating live inference is a separate process requiring the pinned Mac Pro model and engine setup.

## Repository map

| Path | Contents |
| --- | --- |
| `run.py`, `analyze.py`, `report.py`, `eval.jsonl` | Phase I runner, analysis, and synthetic fixtures |
| `results/`, `reference.jsonl` | Phase I responses, metrics, and BF16 reference outputs |
| `phase2/` | Scaling, schema, topology, precision, and mechanism experiments |
| `phase3/` | Frozen corpus, generators, validators, adapters, provenance, and design logs |
| `phase3b/` | Preregistered selection, locked manifests, raw responses, and analysis code |
| `clef2.patch`, `phase2/*.patch`, `convert-clef2.py` | Local decision-head integration, instrumentation, and conversion tools |

All research fixtures and observations are synthetic. The accounting and execution tasks do not describe live blockchain activity. Canonical corpus records contain answer keys and research metadata; only the supplied adapters should construct model-facing requests.

Upstream license texts are included for [llama.cpp](LICENSE-llama.cpp), [ToshLLM](LICENSE-toshllm), and [Cloudflare's checkpoints](LICENSE-Cloudflare).
