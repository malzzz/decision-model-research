# Clef on the four-Vega Mac Pro

Run commands from the root of this checkout. For a fresh installation, start with [the build](#build-provenance) and [the model files](#model-files). Use an Intel Mac with the Xcode Command Line Tools, Git, CMake, Ninja, curl and Python 3.11 or later. The launcher binds to localhost only. It runs one model at a time.

## Try a decision

On the Mac, run one of these commands in the repository root.

```bash
./serve.sh clef
./serve.sh clef-2
```

In another terminal on the Mac, run this inside the same directory.

```bash
curl -sS http://127.0.0.1:18972/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @smoke.json | python3 -m json.tool
```

The invoice in the example is overdue and its total exceeds 1,000. The response has one choice distribution and a probability for the binary field. Use Ctrl-C in the server terminal before switching models. Inputs here are text and JSON only. The compiled server uses a 2,048-token context and accepts at most 512 tokens per decision prompt including the encoded schema. The joint head needs every input row in a single microbatch. For longer records increase the batch and microbatch together and check memory and stability again.

## Repeat the measurements

While the server is stopped, execute these commands in the repository root on the Mac. Each run launches and shuts down its own local server. Keep a new output folder for every comparison.

```bash
export PATH=/usr/local/bin:$PATH
export OUT="repeat-$(date +%Y%m%d-%H%M%S)"
caffeinate -i python3 run.py clef-2
caffeinate -i python3 run.py clef
python3 analyze.py "$OUT"
```

The first three requests are two identical invoices and a reversed case. For the measured pass each request includes only the record, with no labels. All 40 requests carry three questions. The client measures elapsed HTTP time on the Mac, including serialization, tokenization and scoring. It uses a persistent connection, concurrency one, and no shared prefix. The five extra repeated requests and 15 single-field requests are separate diagnostics. Token throughput includes input tokens only. Output tokens are zero. The user-facing score is an expectation, while exact-level accuracy uses the most probable discrete level. Binary accuracy thresholds the true probability at 0.5. Choice accuracy uses the highest-probability option.

The fixtures are fixed synthetic examples. `make_eval.py` includes the answer keys and their checks. Re-running the analysis does not need to regenerate fixtures. The paired bootstrap resamples entire records with replacement 20,000 times, preserving the three related fields on each record. The intervals describe sampling variability within these cases and cannot capture every source of uncertainty.

## Build provenance

The existing ToshLLM engine port starts from [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) at `1579b02545274244eb159d204218d8dfab37baf0` and the engine patches in [ToshLLM v0.89.0](https://github.com/engeldlgado/toshllm/releases/tag/v0.89.0). The additional `clef2.patch` loads the trained schema head when the Qwen4 model has `qwen4exp.decision.type=clef`, uses the final mixed hidden states for all tokens, and keeps the full state and question spans together. It leaves the regular language model path intact. This is a local integration for this build. Do not serve the new GGUF with the regular Qwen4 text server.

To recreate the Intel Mac build, start in a clean checkout of this repository and run

```bash
git clone --depth 1 -b v1.1.1 https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp apply --index --whitespace=nowarn ../tosh-v1.1.1.patch
git -C llama.cpp apply ../clef2.patch
./build-mac.sh
```

The benchmark used the matching precompiled kernel directory copied from the local ToshLLM installation after verifying the shader fingerprints. The build embeds shaders and can compile them at runtime when the precompiled libraries are absent. All model requests used the same x86_64 Release binary, four Metal devices, AMD Flash Attention enabled, layer split, 99 requested GPU layers and FP16 KV where the graph uses KV.

## Model files

* [Cloudflare/Clef](https://huggingface.co/Cloudflare/clef) at `171287b2571042abec9e7b99752aee58216b0ed0` via the [ggml-org Q8_0 conversion](https://huggingface.co/ggml-org/Clef-GGUF/tree/415c1d23f2355fb087cfd4cdb2c04ff6422f4970). The conversion's .src_sha records the same original revision. Clef-Q8_0.gguf SHA-256 is `728801f58fcebb35e60bb2ac0cf63fc33e3137b07581da132c1f0f5c5e2149fe`.
* [Cloudflare/Clef-2](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) converted locally from 33 BF16 shards and joint_head.safetensors. Clef-2-Q8_0.gguf SHA-256 is `8e078afd7cf9e18c4b646e3934777f781a4ef24825369b18871a4c95e94bb36b`. The converter checks the Qwen4 compatibility tokenizer files, BPE ranks, special IDs and regex. Both models retain their own post-trained weights. The models use Q8_0 with mixed precision for norms and tensors that cannot be quantized to Q8_0.

### Clef

Download the pinned GGUF into the launcher's model directory on the Mac.

```bash
python3 download.py ggml-org/Clef-GGUF 415c1d23f2355fb087cfd4cdb2c04ff6422f4970 "$HOME/models"
```

### Clef-2

The conversion ran on Linux with the llama.cpp source available at `./llama.cpp` or `../llama.cpp`. The conversion environment used PyTorch 2.13.0, Transformers 5.12.1, tokenizers 0.22.2, NumPy 2.3.5, safetensors 0.8.0, sentencepiece 0.2.2 and protobuf 6.33.6. Allow space for about 114 GB of source weights and a 59 GB output file. The converter downloads and checks the matching Qwen4 tokenizer compatibility files.

```bash
python3 download.py Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df clef-2
shasum -a 256 -c source.sha256
OMP_NUM_THREADS=12 python3 convert-clef2.py clef-2 Clef-2-Q8_0.gguf
shasum -a 256 -c Clef-2-Q8_0.gguf.sha256
```

The measured conversion used the optional `--ggml-base /path/to/libggml-base.so` argument with a shared library built from unmodified llama.cpp v1.1.1. Omitting it uses the Python quantizer. The recorded digest identifies the exact file tested. Place the verified output at `~/models/Clef-2-Q8_0.gguf` on the Mac.

## Independent reference

The supplemental Linux CPU check used the original BF16 Clef-2 backbone and head with Transformers 5.27.0 and PyTorch 2.6.0. It runs the model repository's `joint_schema_model.py` with a local text tokenizer. The reference excludes the vision encoder from the forward pass. Its timings are excluded from Mac performance.

After conversion, `python3 reference.py` runs that check and replaces `reference.jsonl`. Keep a separate checkout for new reference runs. For new Mac measurements use `python3 analyze.py "$OUT"`. The narrative in `report.py` describes the original experiment and regenerates its published report.
