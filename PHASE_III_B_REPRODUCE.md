# Phase III-B reproduction

Start at the root of [phase-iii-b-clef2](https://github.com/malzzz/decision-model-research/tree/phase-iii-b-clef2). Check out a fresh copy if you want to preserve an unmodified comparison tree. The [preregistration](PHASE_III_B_PREREGISTRATION.md) and [source lock](PHASE_III_B_LOCK.sha256) distinguish the fixed design from the later report. The [corpus card](PHASE_III_A_CORPUS_CARD.md) describes the tasks. Do not use optimized Python mode, which disables assertions.

## Offline replay

No model, network access, secret, or GPU is required to verify saved results and rebuild the tables and plots. Use Linux Python 3.13.12 with NumPy 2.5.0 and Matplotlib 3.11.0. Font availability, BLAS, Python and library versions can affect figure hashes and last-place rounding. The script checks the distributed checksums before regenerating analysis files in place.

```bash
bash phase3b/reproduce.sh
```

For a stronger audit, use a second Python with the [Phase III-A packages](PHASE_III_A_REPRODUCE.md) and reproduce the projected request manifests, SHA-256 token IDs and all independently derived head and state fingerprints. With a previously downloaded encoder this operation is also offline.

```bash
export ENCODER_PYTHON=/absolute/path/to/python3.12
export CLEF_ENCODER="$(mktemp -d)"
"$ENCODER_PYTHON" phase3/design/fetch_encoder.py "$CLEF_ENCODER"
bash phase3b/reproduce.sh
```

The encoder used Python 3.12.3, tokenizers 0.23.3 and PyTorch 2.6.0+cu124 on CPU. To recheck the entire original corpus build as well, run `PYTHON="$ENCODER_PYTHON" bash phase3/reproduce.sh`. The upstream code and compatibility tokenizer hashes are pinned. The optional verification panel requires [these separate BF16 instructions](phase3b/methods_bf.md) only to redo inference.

## Data flow

* [selection.py](phase3b/selection.py) imports [the frozen SystemOne adapter](phase3/adapters/__init__.py). Only the `record` value, containing exactly state and ordered questions, is posted. The two development diagnostics replace only state with the original rule paragraph or the constant `[omitted]`. The expected rejection replaces it with 5,000 copies of a single word. No canonical JSONL line, key, graph, solution or row metadata goes into the model.
* [design.py](phase3b/design.py) determines selection. Each [manifest](phase3b/manifest/) has a gzip JSONL file with IDs, variant names, body hashes, token hashes, lengths and all spans in declared order. Its JSON descriptor pins both that file and the disposable shuffled projection. The projection file contains no keys. Body hashes use compact UTF-8 JSON without key sorting. The input SHA-256 and FNV-1a-64 hashes use little-endian unsigned 32-bit token IDs. A reference to a prior body identifies an alias. The block name seeds a Python Random shuffle except for ordered preflight tests.
* A response in `raw/BLOCK/partNN/rows.jsonl` joins to its [configuration](phase3b/config.json) and exact per-attempt `meta.json` through block, attempt and server index, and to a request through body SHA-256. Each entry saves parsed server JSON, distributions, logits, spans, counters, status and monotonic times. `t` and `end` are seconds since block start. Only valid `test` observations enter scoring. Repeats test drift. Logs are compressed after replacing home paths and peer identifiers. The rule for resolving multiple attempts uses each valid index once.
* [audit_run.py](phase3b/audit_run.py) checks complete allocation, answer normalizations, ordered prompt hashes, head and state fingerprints, exact question and option spans, phase metadata and server counters. It restores aliases and maps wire IDs to canonical fields and letters. The resulting [joined table](phase3b/derived/scored.jsonl.gz) is research-only. Letter probabilities are in A through D order. `b2` identifies the graph subsample. No analysis treats multiple orders as independent observations.
* [Performance](phase3b/performance.py) uses the synchronized post-warmup interval including sentinel time and final drain. It counts successful scheduled tests only. Throughput excludes startup, warmups, negative controls and repeated sentinels. `wall_s` includes model loads and shutdown. Allocated GPU-hours equal summed block wall time times four, even while loading or when a device is idle. These are reservations, not estimated active-kernel time. Latency is end-to-end local HTTP, with nearest-rank p95/p99 and median, grouped by exact field count or half-open 256-token bins. The pilot forecast is ordinary least squares with intercept, token count and fields minus one, summed over the selected unique requests and divided by two clients. The predictors correlate and coefficients are descriptive.
* In `samples.jsonl`, each GPU row is [in-use video bytes, device utilization percent, free video bytes, in-use system bytes] in deduplicated registry-ID order. The order need not correspond to Metal indices. `rss` is per-worker RSS in bytes. The driver records OS swap readings. Sampling every roughly two seconds (0.5 s for capacity probes) omits model loading, includes warmups and can miss short peaks. Device counts are machine-wide. Mapped pages can be shared, so do not sum host and GPU memory. Per-replica busy share measures HTTP occupancy. See [timing](phase3b/derived/throughput.csv) and [replica summaries](phase3b/derived/replicas.csv).

## Repeating live Q8 inference

Use an isolated scratch directory, keeping the published raw files intact. The [Phase II reproduction guide](PHASE_II_REPRODUCE.md) specifies the model conversion and patches. Reuse the Phase II lab binary. The launcher does not compile or patch anything. Its expected path is `~/macpro-llama/phase-ii-clef2/lab/build/bin/llama-server`, with `~/models/Clef-2-Q8_0.gguf`. Verify the real files using `shasum -a 256` or `openssl dgst -sha256` against [the measured digests](phase3b/preflight/mac-hashes.txt). A rebuilt binary with another digest would be a different run and requires an explicit qualification and recorded configuration change.

1. On the Linux client, from `phase3b/`, run `"$ENCODER_PYTHON" selection.py lock --manifest "$TEMP/check" --dest "$TEMP/in"` with TEMP set to a fresh absolute scratch path. Compare each descriptor and gzip manifest to the originals. For each block, copy its JSON descriptor from `manifest` alongside the generated request file in the Mac scratch `in/`. Copy `runner.py` and the newly verified `mac-hashes.txt` into the scratch directory itself. Do not transfer the canonical corpus.
2. On the idle Mac run [fit.sh](phase3b/fit.sh) and check the available Metal devices and per-device memory before inference. Execute the following commands separately from the Mac scratch directory, verifying each stage on Linux before advancing.

```bash
caffeinate -i python3 -u runner.py --port 19440 four pairs
caffeinate -i python3 -u runner.py --port 19444 pilot
caffeinate -i python3 -u runner.py --port 19446 dev
# Only after committing and validating the preregistration and selection lock
caffeinate -i python3 -u runner.py --port 19448 core native graph twins naming
```

3. The Mac used Python 3.9.6. The script launches only loopback processes and stops its own children. A new block loads fresh workers. Two GPU-pair replicas service alternate shuffled indices. If interrupted, inspect logs, preserve prior parts and run the same named unfinished block with the same projection. Each attempt uses a new part directory. Never rerun completed blocks into the same output.
4. Copy Mac `raw/` into a separate Linux analysis checkout's `phase3b/raw/`. Use `python3 audit_run.py qualification`, then `pilot`, `development`, `core` or `final` according to coverage. `python3 effects.py --stage development` uses all 480 development rows. `python3 performance.py pilot` supplies the pilot timing estimates when the selected manifests are present. For final analysis follow the commands in [reproduce.sh](phase3b/reproduce.sh) after the checksum gates. A fresh run has its own timing, telemetry and raw hashes.
5. Use the [primary and dependency methods](phase3b/methods_effects.md), [counterfactual and association methods](phase3b/methods_extensions.md) and [numerical verification methods](phase3b/methods_bf.md) to interpret tables and recreate the plots. The high-confidence convention uses the largest probability, independently of the server's separate confidence field.
