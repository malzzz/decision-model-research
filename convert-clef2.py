#!/usr/bin/env python3
"""Pack the Cloudflare/clef-2 text model and decision head for patched llama.cpp.

Example:
  python convert-clef2.py clef-2 Clef-2-Q8_0.gguf

Requires llama.cpp v1.1.1's gguf-py and conversion directories. Optionally
provide --ggml-base /path/to/libggml-base.so from the same llama.cpp tag to
use the native reference quantizer. No Python from the model repo runs.
"""
import argparse
import ctypes
import hashlib
import json
import logging
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LLAMA = HERE / 'llama.cpp' if (HERE / 'llama.cpp').is_dir() else HERE.parent / 'llama.cpp'
sys.path[:0] = [str(LLAMA), str(LLAMA / 'gguf-py')]
import gguf
from conversion.clef import _ClefHeadMixin
from conversion.qwen4exp import Qwen4ExpTextModel

# The native tiktoken.model is identical in this revision of the base model.
# Use the matching tokenizer-compat files expected by llama.cpp.
TOKENIZER_SOURCE = 'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/'
HASHES = {
    'tokenizer.json': 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
    'tokenizer_config.json': '316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9',
}


def check_vocab(src):
    compat = src / 'tokenizer-compat'
    compat.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        dst = compat / name
        data = dst.read_bytes() if dst.exists() else urllib.request.urlopen(TOKENIZER_SOURCE + name, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Incompatible {dst}')
        if not dst.exists():
            dst.write_bytes(data)
    cfg = json.loads((src / 'tokenizer_config.json').read_text())
    vocab = json.loads((compat / 'tokenizer.json').read_text())
    if hashlib.sha256((src / 'tiktoken.model').read_bytes()).hexdigest() != '0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315':
        raise ValueError('Qwen4 native BPE ranks do not match')
    native = {int(i): v['content'] for i, v in cfg['added_tokens_decoder'].items()}
    added = {v['id']: v['content'] for v in vocab['added_tokens']}
    pattern = vocab['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    if native != added or pattern != cfg['pretokenize_regex'] or not vocab['model']['ignore_merges']:
        raise ValueError('Special tokens or pretokenization differ')


class Clef2(_ClefHeadMixin, Qwen4ExpTextModel):
    model_arch = gguf.MODEL_ARCH.QWEN4EXP
    no_mtp = True

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # Match ggml-org/Clef-Q8_0, whose final one-row head stays BF16.
        if new_name == 'decision.scorer_out.weight':
            return gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def prepare_tensors(self):
        super().prepare_tensors()
        tensors = {k: t for part in self.gguf_writer.tensors for k, t in part.items()}
        hist = Counter(t.dtype.name for k, t in tensors.items() if k.startswith(('dec.', 'decision.')))
        if hist != {'F32': 99, 'Q8_0': 59, 'BF16': 1}:
            raise ValueError(f'Unexpected decision tensors: {hist}')
        if not all(k in tensors for k in ['per_layer_token_embd.weight', 'token_types.weight', 'output.weight', 'token_embd.weight']):
            raise ValueError('Missing input, lexical output, PLE or decision type embeddings')
        if len(self._ple_shards) != self.hparams['split_ngram_parts']:
            raise ValueError('Incorrect number of PLE shards')
        logging.info('Decision tensors %s, PLE shards %d, %d total tensors', hist, len(self._ple_shards), len(tensors))


def native_q8(path):
    # GGML's reference function is thread-safe and each block is independent.
    quant = ctypes.CDLL(str(path.resolve())).ggml_quantize_chunk
    i64 = ctypes.c_int64
    ptr = ctypes.c_void_p
    quant.argtypes = [ctypes.c_int, ptr, ptr, i64, i64, i64, ptr]
    quant.restype = ctypes.c_size_t
    qtype = gguf.GGMLQuantizationType.Q8_0
    original = gguf.quants.quantize
    pool = ThreadPoolExecutor(max_workers=16)

    def shape(s):
        return gguf.quant_shape_to_byte_shape(s, qtype)

    def eager(x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        dst = np.empty(shape(x.shape), dtype=np.uint8)
        n = x.shape[-1]
        rows = x.size // n
        step = max(1, 524288 // n)

        def run(start):
            count = min(step, rows - start)
            size = quant(qtype.value, x.ctypes.data, dst.ctypes.data, start * n, count, n, None)
            if size != count * dst.shape[-1]:
                raise ValueError('Incorrect quantized size')

        if rows <= step:
            run(0)
        else:
            list(pool.map(run, range(0, rows, step)))
        return dst

    probe = np.random.default_rng(181).normal(size=(1025, 1024)).astype(np.float32)
    probe[0] = 0
    np.testing.assert_array_equal(eager(probe), original(probe, qtype))
    lazy = gguf.LazyNumpyTensor._wrap_fn(eager, meta_noop=(np.uint8, shape))

    def dispatch(x, t):
        if t != qtype or x.shape[-1] % 32:
            return original(x, t)
        return lazy(x) if isinstance(x, gguf.LazyNumpyTensor) else eager(x)

    gguf.quants.quantize = dispatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ggml-base', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.output.exists() and not args.dry_run:
        raise FileExistsError(args.output)
    if args.ggml_base:
        native_q8(args.ggml_base)
    src = args.source
    check_vocab(src)
    params = json.loads((src / 'config.json').read_text())
    params['decision'] = json.loads((src / 'joint_head_config.json').read_text())
    if params['model_type'] != 'qwen4_moe' or params['decision']['hidden_size'] != params['text_config']['hidden_size']:
        raise ValueError('Not a Clef-2 checkpoint')
    # Add only the decision head names to the Qwen4 tensor registry.
    head = gguf.MODEL_TENSORS[gguf.MODEL_ARCH.CLEF]
    start = head.index(gguf.MODEL_TENSOR.TOKEN_TYPES)
    gguf.MODEL_TENSORS[Clef2.model_arch] = gguf.MODEL_TENSORS[Clef2.model_arch] + head[start:]
    with torch.inference_mode():
        gguf_model = Clef2(src, gguf.LlamaFileType.MOSTLY_Q8_0, args.output, hparams=params,
                           model_name='Cloudflare Clef-2', dry_run=args.dry_run)
        gguf_model.write()


if __name__ == '__main__':
    main()
