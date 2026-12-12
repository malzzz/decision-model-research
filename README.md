# Decision model research

How quickly can an Intel Mac Pro answer three related questions about a single record? This experiment compares [Cloudflare Clef](https://huggingface.co/Cloudflare/clef) and [Clef-2](https://huggingface.co/Cloudflare/clef-2) on two Radeon Pro Vega II Duo boards, using all four GPUs. Both Q8_0 models ran through the SystemOne API on the same patched llama.cpp v1.1.1 build.

| Metric | Clef | Clef-2 |
|---|---:|---:|
| Correct decisions | 99/120 | 106/120 |
| Records with all three answers correct | 24/40 | 29/40 |
| Median latency per record | 2.860 s | 0.837 s |
| Decisions per second | 1.07 | 3.54 |

Clef-2 delivered **3.31× the throughput** in this single-client test. Its observed accuracy lead was 5.8 percentage points. The paired 95% bootstrap interval ran from −0.8 to +12.5 points, so these 40 synthetic records leave the accuracy ranking uncertain. The test covered text and JSON only.

[Read the report](REPORT.md) · [Inspect the field comparisons](results/paired.csv) · [Reproduce the experiment](REPRODUCE.md)

## Check the published results

Run these commands from the repository root with Python 3.11 or later. The saved responses are sufficient to regenerate the analysis without downloading weights or running inference.

```bash
python3 analyze.py
python3 report.py
git diff --exit-code -- REPORT.md results/paired.csv results/summary.json
```

The [fixtures](eval.jsonl) include the states, questions and answer keys. The [runner](run.py) submits only the states and questions. [Clef responses](results/clef.jsonl) and [Clef-2 responses](results/clef-2.jsonl) contain per-option probabilities, input counts and elapsed times. [BF16 reference outputs](reference.jsonl) provide a separate check of the Clef-2 integration.

## Run on a Mac

Follow the [build and model setup](REPRODUCE.md) before using the launcher. The repository includes the [ToshLLM engine port](tosh-v1.1.1.patch) and a [local patch for the Clef-2 decision head](clef2.patch). Model weights and compiled binaries are excluded. Server logs use home-relative paths and pseudonymous GPU peer groups.

Upstream license texts are included for [llama.cpp](LICENSE-llama.cpp), [ToshLLM](LICENSE-toshllm) and [Cloudflare's checkpoints](LICENSE-Cloudflare).
