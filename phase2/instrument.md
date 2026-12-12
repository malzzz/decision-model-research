# Clef-2 trace and localization guide

## Isolated server instrumentation

Apply [instrument.patch](instrument.patch) after the two Phase I patches in a **separate** checkout. The diagnostic hooks target the static, text-only, one-sequence Clef server. No changes are made to scheduling policy, the training state or saved weights.

```bash
git -C llama.cpp apply ../phase2/instrument.patch
./build-mac.sh
CLEF_TRACE=1 ./serve.sh clef-2
```

The example uses the Phase I launcher's 512-token microbatch. Use the Phase II driver for different sizes. Use separate server invocations for timing comparisons. Without the flags, the server retains its normal response format. Setting `CLEF_TRACE=1` adds a top-level `trace` object to successful text-only joint responses. Setting `CLEF_PROFILE=1` as well enables diagnostic scheduler barriers. Keep the diagnostic endpoint on loopback. Raw logits and fingerprints expose more about the inputs and decisions than the ordinary response does.

### Input accounting

* `prefix_tokens`, `state_tokens`, `schema_tokens` and `suffix_tokens` partition the complete rendered text. Prefix ends just before the observation. Schema begins with the schema heading and includes all field instructions, IDs, options and delimiters, through the final END FIELD. Suffix is the fixed assistant marker and response cue. This definition relies on the pinned Clef template's piece boundaries.
* `total_tokens` and `token_hash` describe the actual concatenated token IDs after each piece has been tokenized. `state_hash` covers state IDs alone. The fingerprint is FNV-1a-64 with offset 14695981039346656037, prime 1099511628211 over four little-endian bytes per token, rendered as 16 lowercase hexadecimal characters. It is a comparison aid, not a cryptographic digest.
* `head_calls`, `head_tokens` and `head_hash` come from the decision head's input setter as it consumes the physical microbatch. Count exactly one call, check both token counts against `usage.input_tokens`, verify the four components sum to that count and compare both hashes. `valid` must be true. `questions`, `options` and `spans` count actual spans before padding. Each interval is zero-based, start inclusive and end exclusive. Intervals follow token order, one instruction followed by the spans of its options, then the next instruction. Verify the expected number and identities of answers, the trace span count, the expected state and complete prompt counts and independent fingerprints when available. The hashes alone cannot detect a change made *before* the template is rendered.
* `logits` are raw option scores in model order, concatenated by field. Choice keys are sorted lexically, noul uses true then false, score uses increasing level ID. The Python reference driver records both canonical anchor labels and native output order.

### Timing

Wall-clock intervals are measured in microseconds with the monotonic ggml clock. Each traced request has independent metadata. A thread-local sample resets immediately before the server loop calls `llama_process`. Input setters and the scheduler callback operate on that same thread. The result carries its copy back to the waiting HTTP handler.

| Field | Measured interval |
|---|---|
| `encode_us` | Entry into the SystemOne handler through parsing, rendering, piece tokenization and task assembly |
| `wait_us` | End of encoding through posting, queueing, processing and receipt of the result |
| `answer_us` | Receipt through formatting of answer probabilities and confidence |
| `serialize_us` | Construction and serialization of the normal response before the trace is appended |
| `decode_us` | Time inside `llama_process`, including graph preparation, head input packing, execution or submission, copies and any waits inside the call |
| `sync_us` | Existing final `llama_synchronize` after the call, including pending device work |
| `backbone_us` | In profile mode, call entry through completion of the final backbone mixer, named `result_norm` |
| `head_us` | From that barrier through completion of `result_decision`, the per-span score tensor |
| `tail_us` | From that barrier until `llama_process` returns |

The decode and sync intervals are **inside** the wait interval. `wait_us - decode_us - sync_us` includes queueing, scheduling, bookkeeping, response delivery and other costs. It does not isolate queueing. The HTTP client additionally pays for transport, dispatch, trace serialization and client processing. The ordinary run has no extra scheduler synchronization. In profile mode the scheduler synchronizes each backend split and the two named boundaries, which can alter overlap, fusion and expert prefetch. A successful profile has all three component fields and their sum equals `decode_us`. The first interval also includes host preparation of the decision masks and other graph inputs. The second includes some backend transfers and synchronization. These are diagnostic intervals, not pure accelerator kernel times. No bus bandwidth or copy-only time can be inferred from final sync alone.

### Architectural interpretation

The relevant locations in the pinned, patched engine are as follows.

* `tools/server/server-decision.cpp` in `init`, `parse_questions` and `fill_task_joint` puts all questions in one prompt and sorts choice options by key. Permuting JSON choice members alone should leave the token sequence unchanged. Changing the mapping of meanings to opaque IDs moves their positions and changes their label associations together. It does not isolate a pure position effect. Clef has a 255-option cap per field here. The 64-span constant in `src/llama-graph.h` is guarded by `llm_graph_pools_spans` for mean, CLS and last pooling. Clef's dedicated span head uses pooling NONE. The implementation has no corresponding 64-question gate in this path.
* `tools/server/server-context.cpp` in `can_split` requires the whole state and schema to fit the physical microbatch. `fill_task_joint` forbids combining requests. `src/models/clef.cpp` in `clef_get_spans` verifies a single unique sequence. A multi-request implementation would require distinct span ownership, one terminal summary per sequence and separation across evidence attention, field attention and memory. The current masks have no such separation.
* In `src/models/qwen4exp.cpp`, recurrent layers and the sparse attention indexer see a causal sequence. `src/llama-memory-hybrid-idx.cpp` in `set_input_kpool` restricts visible complete pools and the partial tail by sequence rank. A later schema should not change earlier state representations in exact arithmetic under identical tokenization and positions. Changes in computation shape, kernel choices or finite precision can perturb this comparison, especially with expert routing. Prepending an auxiliary field changes the anchor's causal context and position.
* In `src/models/clef.cpp`, the head's two evidence-routing layers let every option query attend to all token rows. The option summary for each field reads only that field's own options. Four subsequent layers use bidirectional field self-attention with padding masked as keys, and cross-attention to the full prompt. The final token representation feeds both the field initializer and an additive prior. An anchor appearing first can therefore still be sensitive to later questions. A flip by itself does not identify which of these paths was used.
* For total length T the engine allocates floor(T/2)+1 field rows and max(T−1,1) option rows. At equal T, changing the actual question count mostly changes masks, span bookkeeping and their contents. Adding schema tokens also enlarges the padded head. A single explicit routing score array has T × (T−1) × 16 elements at T greater than one. Its FP32 logical size is about 1 GiB at 4,096 tokens, 4 GiB at 8,192, and 16 GiB at 16,384. This estimate excludes other tensors and backend allocation behavior. It is not a measurement of peak VRAM.

## BF16 localization

[mechanism.py](mechanism.py) runs the pinned Cloudflare BF16 backbone and Python head on CPU with the Phase I reference environment. Use a small selected set. Each JSONL input row must provide `id`, `condition`, `record`, `anchor`, `gold` and, where IDs differ from canonical meanings, `map`. A Phase I binary anchor can use its question ID and `{"true":"true","false":"false"}` as the mapping. Use the same observation ID across all variants. Include one C0 anchor-alone row per ID to enable suffix controls.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 python3 phase2/mechanism.py \
  --input selected.jsonl --output localization.jsonl --model clef-2
```

The tool verifies the tokenizer, Python head implementation and head weights against pinned SHA-256 values. Check the remaining weights with the Phase I manifest. It rejects tokenized states cut by the reference encoder. It records input order, package versions, the input file digest, token counts, fingerprints, positions, logits and probabilities. `full` uses canonical anchor IDs. `all_fields` uses native option IDs. For each observation the C0 representation is computed first, followed by other rows in input order. `comparisons` gives distances to earlier conditions in that order. Rows are written by observation, with the original `input_index` preserved.

Each comparison records the shared token prefix length, exact token ID equality and distances computed on float32 views of the reference BF16 activations. `state` covers all state-token hidden rows, `anchor_mean` pools the raw instruction span, and `terminal` uses the last token entering the head. Further stages are the normalized instruction and option means, routed options after each evidence layer, the anchor field entering the first decoder layer, each of its four layer outputs and the normalized final field. Option rows are aligned by canonical ID. `rel_l2` divides the norm of the difference by the earlier representation's norm. `cosine` flattens the corresponding matrices, and `max_abs` is the largest absolute coordinate change.

Head interventions reuse each saved backbone output in memory. They diagnose sensitivity to specific computational paths. Their distributions need not represent naturally occurring prompts.

| Intervention | What changes |
|---|---|
| `mask_sham` | Supplies a fully permissive Boolean self-attention mask to each field decoder layer. Compare with `full` to detect mask implementation effects. |
| `mask_fields` | Uses the same shape but blocks auxiliary field keys for the anchor in all four self-attention layers. Full token memory, option evidence and the terminal summary remain. Compare with `mask_sham`. |
| `solo_full_memory` | Passes only anchor metadata to the head. All token rows, including auxiliary text, remain visible in memory. The number of field and option rows changes. Compare with `mask_fields` to check sensitivity to the implementation of field isolation. |
| `solo_c0_terminal` | Also replaces the last hidden row with its C0 counterpart. This affects both the terminal summary and the final memory row. |
| `prefix_live_suffix` | When the first field and all preceding IDs exactly match C0, remove auxiliary memory and field metadata. Keep the variant's common-prefix hidden rows and contextualized assistant suffix under C0-shaped indexing. |
| `prefix_c0_suffix` | Same as the preceding intervention, but restore the C0 assistant suffix. The residual contrast with full C0 reflects different upstream values on otherwise identical prefix tokens. |

The same-shape field mask is the most direct intervention on the explicit field-to-field pathway. The suffix swaps alter both global and memory inputs. Their effects need not add linearly. Compare reordered fields with care because moving an anchor can change its own hidden rows before the head. Numerical outliers selected after observing the Mac results are diagnostic examples and cannot provide unbiased prevalence estimates.
