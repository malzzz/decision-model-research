# Phase II-E conversion design

Each GGUF carries the trained Clef-2 decision head and the same text tokenizer. All input weights come from [Cloudflare/Clef-2 at 0fe0dd3](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df). The [Phase I converter](../convert-clef2.py) supplies the tensor mappings, tokenizer checks, and Q8_0 code. The [Phase II converter](precision.py) changes the storage policy and adds checks on controlled pairs.

| ID | Eligible backbone matrices | Decision head | Use |
|---|---|---|---|
| E0 | BF16 | BF16 | Original PyTorch reference on Linux CPU |
| E1 | Q8_0 | Mixed | Phase I Mac baseline |
| E2 | Q8_0 | F32 | Compare with E1 for head precision |
| E3 | Q6_K | F32 | Compare with E2 for reducing backbone precision |
| E4 | Q4_K | F32 | Compare with E2 and E3 for reducing backbone precision |
| E5 | Q4_K | Mixed | Compare with E4 for head precision and with E1 for backbone precision |

The 554 eligible matrices are identical by name and shape in each configuration. The Q4 condition uses uniform Q4_K blocks on those matrices (GGUF file type MOSTLY_Q4_K_S). This keeps the intervention consistent across layers and leaves conventional Q4_K_M mixed recipes untested. The other 328 backbone tensors include 324 F32 tensors such as norms and routing weights, one F16 four-coefficient PLE convolution, and three Q8_0 tables. The token embeddings, output lexical lookup, and n-gram table stay fixed to control the two embedding lookups and the head’s lexical prior. The n-gram table has 128 coefficients per row, shorter than a 256-element K block. It alone accounts for 20.27 GiB, most of the host-mapped model size in E1.

The head includes all 160 tensors with names starting with `dec.`, `decision.` or `token_types.`. The mixed condition uses 59 Q8_0 tensors, 100 F32 tensors and a BF16 final readout. F32 storage on every head tensor adds 320,342,016 bytes (305.5 MiB). The F32 matrices preserve the BF16 source values exactly. This tests weight storage precision. Kernel arithmetic on the Vega GPUs can still use lower precision.

## Rebuild

Start in the repository root and use the Linux conversion environment described in [REPRODUCE.md](../REPRODUCE.md). The environment for the BF16 reference is separate. The measured converters used the v1.1.1 Python modules and the unmodified v1.1.1 native quantization routines. To build the shared library without disturbing the patched server, extract the source at the pinned commit into a temporary directory. Keep the existing `llama.cpp` clone in this repository or its parent for the Python imports.

```bash
set -eu
WORK="$(mktemp -d)"
ENGINE=llama.cpp
test -d "$ENGINE" || ENGINE=../llama.cpp
mkdir "$WORK/vanilla"
git -C "$ENGINE" archive 1579b02545274244eb159d204218d8dfab37baf0 | tar -xf - -C "$WORK/vanilla"
cmake -S "$WORK/vanilla" -B "$WORK/quant" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$WORK/quant" -j 12 -t ggml-base
LIB="$WORK/quant/bin/libggml-base.so"
python3 phase2/precision.py --ggml-base "$LIB" --self-test
python3 download.py Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df "$WORK/clef-2"
(cd "$WORK" && sha256sum -c -) < source.sha256
OMP_NUM_THREADS=12 python3 phase2/precision.py --source "$WORK/clef-2" \
  --output "$WORK" --ggml-base "$LIB" --models E2 E3 E4 E5
```

The full run needs approximately 114 GB for source weights and 196 GB for outputs. Conversion runs sequentially. `--models` can restrict the run to one or more configurations. E5 needs E4 in the same output directory. Existing outputs and partial files are protected against overwrite.

## Verification and limits

* A 1,025-row seeded probe including one all-zero row exercises multiple native quantization chunks and a short final chunk. Q8_0, Q6_K and Q4_K must each agree byte for byte with the corresponding single-pass GGML reference implementation. The probe's reconstruction error checks the quantizer path only. It is not an estimate of model decision error.
* E2, E3 and E4 independently convert the same source values. E5 copies E4 backbone bytes directly and applies the Phase I head policy to the original values stored losslessly in E4. The converter checks that every changed head matrix has zero low half-words, as required of BF16 values widened to F32. No already-quantized matrix undergoes another quantization pass.
* Replaying the same operation on E2 in memory must recover the full E1 SHA-256 digest in [the pinned checksum](../Clef-2-Q8_0.gguf.sha256). This tests the container layout, backbone, head transformation, and tokenizer together.
* Each output has a JSON sidecar with total bytes, file SHA-256, separate backbone and head byte counts, type counts and group digests. A group digest covers name, type, shape and raw tensor bytes in lexical name order. The E2/E3/E4 heads and the E4/E5 backbones are required to agree within their groups.
* E0 and the Mac differ in runtime, device, hidden-state arithmetic and quantization. E0 agreement measures the combined discrepancy. Compare the matched Mac pairs to narrow down the effects of particular storage and associated kernel changes.

## Verified output files

| ID | File bytes | SHA-256 |
|---|---:|---|
| E2 | 59,502,476,416 | `f66d91b4db09db230f3a972d4f09d5e764c21b682a53b95be48ed464c77ca438` |
| E3 | 51,268,654,208 | `623d10f8cf8cfcf6d5ba6ed08f544efc4e549761d517e6ad81858083277b92b6` |
| E4 | 42,503,617,664 | `2a83541eed02788e1c020a138adbef3e9380a7af06490d7eade26c926b016e1b` |
| E5 | 42,183,275,648 | `5de54076d8cb0fb7a2a78cead4f4375cae67940be2a68ffe7289f153f81f22fa` |

The full E1 replay matched the pinned Phase I digest. E2, E3 and E4 had identical F32 head digests. E4 and E5 had identical Q4_K backbone digests. These checks establish storage equivalence for the controlled tensors. Probability agreement is evaluated separately.
