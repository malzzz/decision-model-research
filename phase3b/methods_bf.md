# BF16 numerical verification

This check asks whether two implementations agree on the same inputs. The original weights provide a numerical reference. Ground truth still comes from the frozen solvers. The comparison changes precision, device, inference code and kernels together. The same observation cannot count as an independent replication.

## Selection fixed ahead of confirmatory inference

Use only the five core inputs per primary observation, in this order. S0 is followed by S1 common first and last, then S5 common first and last. The [random manifest](manifest/bf_random.json) fixes 24 observations and 120 projected bodies, including their token hashes. Within each family and confirmatory split, take the two lowest SHA-256 digests of the UTF-8 string `III-B/BF16/20261212/` concatenated with the observation ID. This is a stratified observation sample. It covers 12 known designs and 9 unseen designs across 24 observations. A single development-only timing check uses the upper median of the 480 S1 common, anchor-last requests sorted by encoded length and ID. It is excluded from all comparisons.

After the complete core Q8 pass, remove the 24 random observations. Within each split take up to two additional observations per row below, in table order. Remove previously selected IDs after each row. Break ties by ascending observation ID. Do not fill a vacant slot by lowering the threshold. This allows up to 20 diagnostic observations or 100 additional requests. These examples deliberately favor extremes and may regress toward the mean on a second implementation.

| Category | Q8 criterion in the core set |
|---|---|
| High-confidence reversal | An S1 versus S5 top-choice difference at either matched position. Rank by the greatest winning probability on either side at a position with a change. Require at least 0.90, including wrong-to-wrong changes. |
| Improvement | Greatest strictly positive order-averaged S5 NLL minus S1 NLL |
| Regression | Most negative strictly negative order-averaged S5 NLL minus S1 NLL |
| Stable | Smallest maximum absolute probability movement over all ten pairs of the five anchor distributions and all four options |
| Long | Largest maximum encoded token count across the five core prompts |

The [selector](bf_panel.py) recomputes the frozen random panel. It verifies all 720 Q8 observation IDs, bodies, token counts and gold letters against the frozen projections before selecting the tails. The actual diagnostic list follows from the committed rule. Numerical ties use the first letter in A, B, C, D order.

## Fidelity measures

The [reference runner](bf_reference.py) passes only the SystemOne projection to the pinned encoder. It checks the frozen SHA-256 over little-endian uint32 token IDs and the complete token sequence and attention mask in the batch. There is one sequence per call. The [comparison script](bf_analysis.py) joins Q8 and BF16 by exact body SHA-256, checks both token SHA-256 and FNV-1a-64 against the Q8 manifests, and verifies that the saved logits reproduce the full distributions. The Mac input audit separately verifies the head fingerprint.

Report top-choice agreement, disagreements where either system is at least 90% confident, maximum component drift and equal-weight Jensen–Shannon divergence in nats. Report anchor and auxiliary fields separately. Report the number of position-specific winner changes on Q8, changes also present in BF16, and exact matches to both the old and new winner. Matching a correctness change is a separate, weaker requirement. Probability losses use the shared floor of 1e-12. S1c−S5c, S1c−S0 and S5c−S0 are gains favoring the left condition. Compute comparison minus focal loss for each position, then average the two values within the observation. Equality of signs includes zero matched to zero. In the summary, `mean_nll_q8` and `mean_nll_bf16` under each contrast are mean gains.

For random-panel NLL gains only, show estimates per split and a standardized combined estimate with weights 2/3 for new instances, 1/3 for new structures and equal family weights in each. Preserve the pairing of implementations and both positions. Resample two whole observations with replacement per family and split, with 10,000 draws from NumPy seed 310362. The three 95% percentile intervals in `ci_q8_bf16_difference` correspond to Q8 gain, BF16 gain and BF16 gain minus Q8 gain. With only two observations per stratum, the intervals are descriptive and can be too narrow. Other summaries, including fidelity counts and sign matches, reflect the unweighted sampled fields or observations. Report selected observations separately, with no population inference from these extremes.

## Reproduction

Run in `phase3b/` from a checkout that includes the Phase III-A files and the original weight manifest. Use the [Phase II reference environment](../PHASE_II_REPRODUCE.md), Linux CPU, Python 3.12, torch 2.6.0+cu124, Transformers 5.27.0, safetensors 0.8.0 and tokenizers 0.23.3. The original model used PyTorch SDPA and eager experts. The reference fallback for causal convolution and gated delta operations is expected on this CPU. Softmax is evaluated on logits promoted to float32. The code verifies 33 original shards, the joint head and five configuration, encoder and tokenizer files before loading. Review the pinned Python module before execution.

```bash
# Commands below assume a fresh scratch directory and the reference environment.
export MODEL="$(mktemp -d)/clef-2"
python ../download.py Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df "$MODEL"
python ../phase3/design/fetch_encoder.py "$MODEL"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
python bf_panel.py freeze
python bf_reference.py smoke "$MODEL" --out "$MODEL/smoke.jsonl"
# Only after a complete audited Q8 core pass, with derived/scored.jsonl.gz
python bf_panel.py select
python bf_reference.py run "$MODEL" --out "$MODEL/reference.jsonl"
```

For a fresh comparison use `python3 bf_analysis.py --raw "$MODEL/reference.jsonl" --dest "$MODEL/replay"` with the analysis environment containing NumPy and Matplotlib. For an offline audit of saved results use `python3 bf_tests.py`, `python3 bf_panel.py select` and `python3 bf_analysis.py`. The reference runner refuses to overwrite existing results. Use `--resume` only for an interrupted file with a complete JSON line per successful request, with matching model and input hashes. Preserve any interrupted copy. Verification failures stop the comparison until resolved. No case substitution or outcome-based reruns.
