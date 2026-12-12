# Reproducing the Clef-2 experiments

The baseline is the private decision-model-research repository at `b0fb84d618b8d261478cde72bb730d34afd11746`. Phase II lives in `phase2/`. Phase I scripts and responses retain their original names and hashes. All code in this guide assumes a separate work directory for experimental outputs. The scripts do not require API credentials or upload observations to a service.

## Inspect saved runs

On Linux the analysis uses Python 3.13.12, NumPy 2.5.0 and Matplotlib 3.11.0. The raw data includes locally generated observations, per-option distributions and trace diagnostics. From the repository root, reproduce the tables and plots with the following commands.

```bash
sha256sum -c MANIFEST.sha256
sha256sum -c PHASE_II_MANIFEST.sha256
cd phase2
python3 schema_analysis.py
python3 exact_analysis.py
python3 localize_results.py
python3 panel_analysis.py
python3 flash_check.py
python3 check_scale.py
python3 phase_validation.py
python3 utilization.py
python3 sustained.py
python3 placement.py
python3 metrics.py
python3 draw.py
python3 fidelity.py
```

The Phase I manifest covers only its tracked inputs. See [the additional checks](phase2/instrument.md) for the trace format. Each Mac block under `phase2/raw/` has metadata, JSON lines of responses, server logs, and, when enabled, accelerator/RSS samples. Times in a block are seconds since the driver started, on a local monotonic clock. Keep the JSON order when reading and replaying. Never pass a row's answer key to the model. The body hash is over the compact JSON of `record` only, encoded as UTF-8 without ASCII escaping. Generated token count must be zero.

## Recreate the source and fixtures

Follow [the Phase I model instructions](REPRODUCE.md) for the pinned downloads. The Mac input is the original `~/models/Clef-2-Q8_0.gguf`, SHA-256 `8e078afd7cf9e18c4b646e3934777f781a4ef24825369b18871a4c95e94bb36b`. For the independent Linux checks download the Cloudflare checkpoint into a new directory named `clef-2`. Use the Phase I converter's `check_vocab` routine or [Phase II conversion](phase2/precision.md) to populate the pinned `tokenizer-compat` directory. The generation script checks native BPE and compatibility files. Verify all original weights with `sha256sum -c source.sha256` from their parent. No model files are committed.

Use the reference Python environment (PyTorch 2.6.0+cu124, Transformers 5.27.0, tokenizers 0.23.3, NumPy 2.5.5, safetensors 0.8.0). MODEL below is the absolute path to that checkpoint. The independent encoder and model checks import the pinned Cloudflare `joint_schema_model.py`. Review it before running. The reference run used the Linux host's CPU, not its GPU.

```bash
cd phase2
python3 corpus.py
python3 stimuli.py "$MODEL"
python3 prepare.py
python3 audit_inputs.py --model "$MODEL"
```

The blind commitment choices were collected separately on the 20 solo messages, exposing no keys or model outputs to the second assistant. They are preserved in [commitment_blind.json](phase2/data/commitment_blind.json). See [corpus design](phase2/corpus_notes.md). The token audit recomputes every accepted traced prompt using Cloudflare's encoder, then checks the wire-body hash, state and prompt token IDs via 64-bit fingerprints, option and instruction spans, the four-part token sum, valid span flag, physical head call count and head fingerprint. It checks the server logs for cache hits and truncation. Hashes validate this path against accidental omissions, not cryptographic equivalence of the models.

## Isolated Mac build

Use an empty folder on the Mac, a separate clone of the research repository and the Phase I prerequisites. Never point this script at the user's generation build. From the research checkout on the Mac, set the work directory and prepare it as follows.

```bash
ROOT="$PWD"
WORK="$HOME/macpro-llama/phase-ii-clef2"
mkdir "$WORK"
cp -R phase2/data "$WORK/"
cp build-mac.sh smoke.json phase2/{run_mac.py,blocks.sh,capacity.m} "$WORK/"
cd "$WORK"
git clone --depth 1 -b v1.1.1 https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp apply --index --whitespace=nowarn "$ROOT/tosh-v1.1.1.patch"
git -C llama.cpp apply "$ROOT/clef2.patch"
./build-mac.sh
mkdir stock
cp -R build/bin stock/
git -C llama.cpp apply "$ROOT/phase2/instrument.patch"
./build-mac.sh
clang -framework Foundation -framework Metal -fobjc-arc capacity.m -o capacity
./capacity
```

The measured installation used a clone of the original Phase I source and the existing matching, precompiled Metal shader libraries in each binary directory. Those are optional for the embedded shader build. Record actual binary hashes in each metadata file. Only the code before the trace patch is called stock in the driver. Both stock and traced builds include the Phase I ToshLLM and Clef-2 patches. The original `~/macpro-llama/v1.1.1-tosh` directory was read only for this experiment. The final driver incorporates the later address-reuse fix, load scheduler and isolated model directory. The initial runs predate the optional `rate` and `due` fields. Check [actual block metadata](phase2/derived/blocks.json) for dates and engine hashes.

## Replay a block

Run `./blocks.sh NAME` in WORK, one block at a time. The [block definitions](phase2/blocks.sh) contain model settings, seeds and ports. The [driver](phase2/run_mac.py) creates a new output directory and refuses to overwrite one. Always check free memory, other GPU clients and logs before advancing. Do not run the whole ladder blindly. Use the supplied driver from a fresh copy of WORK or assign fresh block names to repeat. The original baseline captured two warmups, five valid test requests and a known oversized negative control. The initial failed port preflight (`raw/profile`) has no scores. The successful profile pilot uses `raw/profile1`.

For full offline analysis, copy the block folders back into `phase2/raw` in a separate checkout. Treat the two reference JSONL files saved directly under `raw` and the historical BF16 pilot separately from Mac block folders. Metadata files are authoritative for which settings were measured. Fresh timestamps and timing columns will change.

## Block map and measurement conventions

Use `./blocks.sh` with the name in the first column. In WORK, keep the copied launcher and the data directory together. The extra control scripts listed later should also be copied to WORK. The initial `--ctx` argument is a floor, the actual server command in each metadata file uses the larger of that value and the requested physical batch size. Timings from the profile probes are diagnostic and are excluded from ordinary throughput. If using an alternative host, check the device indices and the paths in the scripts before running.

| Block | Inputs and purpose |
|---|---|
| baseline, trace, profile | Compare a copy of the Phase I engine, trace without callback, and a separate profile run. The first two include the oversized control. |
| c | Seeded permutation of 100 × 11 cases, with telemetry polling off. |
| historical | Two repetitions of each scheduling variant. |
| stairs | Increasing question count through 65 with synchronized stage timing. |
| count | Three independent permutations of the same three observations at seven sizes. |
| fixed | 1, 8, 32 and 64 fields, equal encoded length within a given observation. |
| b512, b1024, b2048, b4096 | Sequential length blocks. Shuffle the feasible field counts, positions, observation keys and context types within a length. |

State and schema lengths exclude the common 36-token prefix and 18-token suffix. A uses three tables for room bookings, freight and exhibition details. Each has nine rows and eight binary attributes or tests per row. The same anchor is first in every nested request. Fixed-length rows append repeated “Note” tokens to the state, which controls the tensor shapes but changes content. No semantic conclusion relies on these filler controls.

B uses two four-room observations with opposite keys for the first field. Background lines either corroborate current facts for the named rooms or describe other, named rooms. Repeated evidence is relevant but partly redundant. The complete authoritative table is inserted at the start, midpoint or end of those lines. Individual supporting lines can occur outside that table. Thus this is an easier condition than evidence scattered across a document. Both room tables recur across contexts. Field counts and question IDs are nested, and raw lengths are verified by `audit_inputs.py`. The long contexts consist of controlled repetitive prose, not a natural document benchmark.

The client sends only one observation per request. It measures elapsed wall time including JSON encoding and reading the HTTP response via persistent local connections. Warmups, model load and deliberate rejections are excluded. Except for the explicit load experiments, aggregate serial throughput divides the count by summed request seconds. The empirical p95 and p99 for A, B and D use nearest ranks; with fewer than 20 samples both can equal the observed maximum. Phase E uses interpolated percentiles and the elapsed block window. Neither estimates a production tail SLA.

For memory and utilization, sample `ioreg -a -r -c IOAccelerator -d 1` plus `ps` about every 0.4 s. Keep the first accelerator entry for each registry ID. Channels follow sorted IORegistry IDs, which are not necessarily the Metal indices. Sum simultaneous device-wide video memory use, also preserve the busiest device, and sum server RSS across processes. RSS includes mapped data and can double-count shared pages for replicas. These are sampled high-water marks during requests. They can miss short peaks and include unrelated display allocations. The four-channel utilization mean includes idle devices. An empty final synchronization queue cannot measure PCIe transfer cost. See [timing boundaries and masks](phase2/instrument.md).

## BF16 mechanism diagnostics

In `phase2/` after the C analysis, run the following with the reference environment. The model path and source hashes must match the original release.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
python3 select_bf16.py
python3 check_flips.py
for subset in initial_bf16 localization check_flips; do
    python3 mechanism.py --model "$MODEL" --input "data/$subset.jsonl" --output "raw/$subset.jsonl"
done
python3 localize_results.py
```

Use a fresh output path for reruns because the reference script refuses to overwrite raw evidence. [Selected extremes and seeded controls](phase2/derived/selection.json) are separate from [validation of observed transitions](phase2/derived/flip_reference.csv). The latter intentionally takes cases with changes on the Mac. Treat their BF16 match rate as conditional on selection. The mechanism program checks the terminal summary, state rows, option pathways and intermediate field vectors. The mask interventions reuse the same hidden states. They are sensitivity probes, not a new inference method.

## Larger prompts

The measured Metal single-buffer maximum was 3,758,096,384 bytes per GPU. See [the query](phase2/capacity.m) and [the device results](phase2/capacity.txt). The original head alone forms a score tensor with shape [T, T−1, 16] in FP32. At T = 8,192 this is 4,294,443,008 bytes, beyond one Metal buffer. The [bounded patch](phase2/bounded.patch) is opt-in, used only by a separate lab binary. It caps padded **rows** at 96 questions and 192 options while preserving one spare question, all real options and the complete token memory. The local guard rejects more than 95 real questions or 192 total options. This changes a graph shape and can change rounding. It never splits a request.

On the Mac copy `phase2/{bounded.patch,build_bounded.sh,fit.sh}` to WORK. The next set of commands uses the copy of the traced sources already there. Run the guard and inspect the comparison results before continuing.

```bash
./build_bounded.sh
./blocks.sh guard
./blocks.sh bridge
./blocks.sh compact_stairs
./fit.sh > raw/fit.txt
TOSH_FA_AMD_PREFILL_DECOMPOSED_DISABLE=1 ./fit.sh > raw/fit-flash.txt
```

The 193-option guard deliberately returns HTTP 400. The bridge compares 19 prompts with matching original-padding inputs. On the analysis host, run `python3 check_scale.py` after copying the block folders. It writes [repeat checks](phase2/derived/stability.csv) and [field-level validation](phase2/derived/validation.csv). Use `python3 metrics.py` for resource and speed summaries. The first profile block labels, padded shapes and timing signals are described in [the trace guide](phase2/instrument.md).

The fit tool estimates model, context, and compute MiB for each backend without running the model. Compare live GPU compute reservations on smaller blocks with the estimates. Host planning can differ because the fit tool has no SystemOne task. Two 8K conditions used the same four center-position prompts. Block `short8` uses the default AMD prefill strategy. Block `flash8` disables decomposition, retaining the requested Flash Attention path. Run `compact_b8192` for the full randomized 8K block with the latter setting. To check the largest pilot discrepancy on CPU, run the following from the Linux phase2 directory in the BF16 environment.

```bash
python3 long_check.py
python3 mechanism.py --model "$MODEL" --input data/long_check.jsonl --output raw/long_check.jsonl
```

## Deployment and precision

The GPU selectors in [blocks.sh](phase2/blocks.sh) use the patched Metal physical-device list. Keep request batching disabled. Blocks `d4`, `d2` and `d1` use a single closed-loop client. Only the one-GPU case explicitly keeps layers on the CPU. Blocks `d4load`, `d2load` and `d22load` have the same ordered sequence of 40 requests and deterministic arrival schedule of one record every 400 ms. Each of two clients owns every other arrival. For two replicas, clients connect to different loopback ports serving disjoint physical GPU pairs. One request can be outstanding per client. When late, each client keeps the original arrival timestamp and submits as soon as possible. Scheduled latency includes that client queue. Ordinary HTTP latency begins at submission. These experiments show effective capacity under a finite backlog. They do not establish sustainable open-loop tail latency above capacity.

For E2–E5 start from [the pinned BF16 conversion](phase2/precision.md). Place each verified GGUF in `WORK/models` on the Mac. `transfer.py` takes an SSH destination, Linux weights directory and a list of IDs, optionally `--root` with the Mac directory relative to the login home. It compares 64 MiB SHA-256 chunks read back from the Mac to the corresponding Linux chunks. The original full-file hashes and per-group digests are in [the conversion metadata](phase2/data/quant). Run transfers separately from timed inference.

Each E block uses the same 40 Phase I records, three fields each. Analysis scores only the first pass against the independent keys and [the original BF16 results](reference.jsonl). Quantized weights can change both the numerical values and the execution kernels. F32 head storage preserves the BF16 source values. It does not enforce F32 arithmetic. The K-block variants deliberately leave the embedding tables and vocabulary lookup at Q8_0. Re-running the 40 records through the reference model is optional; use the original Phase I reference script in a separate scratch checkout if desired.

## Additional controls and run order

The post hoc exact-position comparison uses a new unrelated field variant C3T on the original 100 observations. After generating `data/c.jsonl`, run `python3 exact_control.py "$MODEL"` in `phase2`. On the Mac copy the resulting file into `WORK/data` and [extra.sh](phase2/extra.sh) into WORK. Run `./extra.sh` separately and copy its `raw/exact` output back before running `python3 exact_analysis.py`. The allowed phrases and their deterministic order are in the script. The encoder verifies the identical anchor span and option offsets. The [follow-up analysis](phase2/exact_results.md) separates byte-identical duplicates from actual rewordings.

After reviewing the 8K evidence and preflight plan, the next blocks were `flash16` for the four-case pilot, `exact` for the supplemental schema control, then `compact_b16384` for the full 16K sweep. Both longer lengths use the lab binary with bounded padding and forced Flash prefill. No claim about the stock implementation at those lengths follows from them. Leave the default estimator-only 16K plan unexecuted. The helper script `flash_check.py` reads the independent BF16 outlier and compares all its fields. Run `check_scale.py` and `phase_validation.py` to check repeat consistency, overlap, client assignments and launch metadata. Only successful blocks enter the aggregates.

## Complete BF16 panel

This additional untimed run addresses selection on Mac outliers. Run `python3 reference_panel.py "$MODEL"` with the same reference environment, followed by `python3 panel_analysis.py`. Use 24 CPU threads as above. The panel keeps one result per distinct serialized body and resumes from `raw/reference_panel.jsonl`. Start fresh if changing the model or software. The program evaluates C0, C2, C3 and C3T from the frozen inputs. It scores all 400 condition-observation slots by body hash and checks token fingerprints. The 29 identical C3/C3T inputs use the same reference result. No reference result is used as a label. [Paired scores](phase2/derived/panel_comparisons.csv) include exact two-sided McNemar tests and 20,000 paired bootstrap draws by observation.

## Extended load check and numerical acceptance examples

After the short topology runs, `./blocks.sh prefetch_off` isolates turning off `TOSH_PLE_PREFETCH` on four GPUs. Copy [sustain.sh](phase2/sustain.sh) to WORK and run it once. This longer control reverses the original order of the four-GPU and replicated configurations. It uses 160 requests, two clients, seed 4531 and one arrival per 1/2.25 seconds. From `phase2`, run `python3 sustained.py`. The per-arrival file includes delay before submission, HTTP service time, elapsed time from scheduled release and time inside the server task. Summed RSS for two processes may count shared file-backed pages twice.

The measured baseline is E1 with `Clef-2-Q8_0.gguf`. For the other deployments use `./blocks.sh e2` through `./blocks.sh e5` one at a time. The sole timing data for these models is the Mac client. Each model receives the same two seeded permutations of 40 records after two warmups, for 80 timings per model. Interpret comparison thresholds as examples for this sample. The BF16 CPU outputs provide an independent numerical target, while correctness is determined by the fixture keys. Use `python3 fidelity.py` to regenerate the per-field, per-family and paired tables and probability plot.

For a clean rebuild of the main fixtures without modifying saved files, run `./verify_data.sh "$MODEL"` from `phase2/` under the BF16 reference environment. To check downloads use the existing `source.sha256` and the quantization sidecars. Preserve the original response order for measured performance. Use a separate destination to avoid overwriting the published outputs.

## Single-GPU variants and higher load

The lower-precision model buffer measurements motivated a separate post hoc topology check. After estimating capacity with the fit tool and stopping all other servers, run [single_quant.sh](phase2/single_quant.sh) from WORK. It tests E4 then E3 on device 3 with the same two 40-record permutations as the main E runs. Check the fit estimates, actual loaded layers, free memory and outputs before proceeding. A short context fitting one device does not establish long-context feasibility.

[high_load.sh](phase2/high_load.sh) compares four single-device E4 replicas, two two-device E1 replicas, and four single-device E3 replicas at a fixed 6.5 records/s. It checks free video memory before each deployment. Both scripts require the fit target from `fit.sh`, the isolated GGUFs under `WORK/models`, and the traced engine. No server accepts a batch of multiple records. Copy the output blocks and fit estimates into `phase2/raw`, then run `python3 placement.py`. Both post hoc comparisons use the same 40 records as E. Do not count them as new accuracy samples.
