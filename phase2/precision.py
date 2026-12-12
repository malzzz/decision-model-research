#!/usr/bin/env python3
"""Produce the matched Clef-2 GGUFs for Phase II-E with llama.cpp v1.1.1.

Run --self-test first. Use --models E2 E3 E4 E5 for a sequential conversion.
No lower-precision tensor is ever converted from an already quantized tensor.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import logging
import math
import struct
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phase_one", ROOT / "convert-clef2.py")
p1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1)
gguf = p1.gguf
Q = gguf.GGMLQuantizationType
F = gguf.LlamaFileType
TARGET = {"E2": Q.Q8_0, "E3": Q.Q6_K, "E4": Q.Q4_K, "E5": Q.Q4_K}
FTYPE = {Q.Q8_0: F.MOSTLY_Q8_0, Q.Q6_K: F.MOSTLY_Q6_K, Q.Q4_K: F.MOSTLY_Q4_K_S}
FIXED = {"per_layer_token_embd.weight", "output.weight", "token_embd.weight"}
REVISION = "0fe0dd34811ce7402715d7f37ea48ae3147394df"
PIN = "1579b02545274244eb159d204218d8dfab37baf0"
E1 = (ROOT / "Clef-2-Q8_0.gguf.sha256").read_text().split()[0]


def is_head(name):
    return name.startswith(("dec.", "decision.", "token_types."))


class Experiment(p1._ClefHeadMixin, p1.Qwen4ExpTextModel):
    """Same architecture, merge policy, metadata and tokenizer as Phase I."""
    model_arch = gguf.MODEL_ARCH.QWEN4EXP
    no_mtp = True

    def __init__(self, src, target, path):
        self.target = target
        params = json.loads((src / "config.json").read_text())
        params["decision"] = json.loads((src / "joint_head_config.json").read_text())
        if params["model_type"] != "qwen4_moe" or params["decision"]["hidden_size"] != 2048:
            raise ValueError("Unexpected architecture")
        super().__init__(src, FTYPE[target], path, hparams=params, model_name="Cloudflare Clef-2")

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if is_head(new_name) or self._tensor_requires_f32(new_name, bid, n_dims):
            return Q.F32
        if new_name in FIXED:
            return Q.Q8_0
        if new_name.endswith(".ple_conv1d.weight"):
            return Q.F16  # four coefficients per row
        return self.target

    def prepare_tensors(self):
        super().prepare_tensors()
        tensors, = self.gguf_writer.tensors
        if len(self._ple_shards) != 128 or len(tensors) != 1042:
            raise ValueError("Incomplete conversion")
        validate({k: t.dtype for k, t in tensors.items()}, self.target, True)


def validate(types, target, full):
    head = Counter(v for k, v in types.items() if is_head(k))
    body = Counter(v for k, v in types.items() if not is_head(k))
    body_ref = Counter({Q.F32: 324, Q.F16: 1, Q.Q8_0: 3})
    body_ref[target] += 554
    head_ref = {Q.F32: 160} if full else {Q.F32: 100, Q.Q8_0: 59, Q.BF16: 1}
    if body != body_ref or head != head_ref or any(types[k] != Q.Q8_0 for k in FIXED):
        raise ValueError((body, head))


def install_native(lib_path, workers):
    """The Phase I Q8 routine and two K-block GGML reference paths."""
    p1.native_q8(lib_path)
    fallback = gguf.quants.quantize
    lib = ctypes.CDLL(str(lib_path.resolve()))
    quant = lib.ggml_quantize_chunk
    ptr, i64 = ctypes.c_void_p, ctypes.c_int64
    quant.argtypes = [ctypes.c_int, ptr, ptr, i64, i64, i64, ptr]
    quant.restype = ctypes.c_size_t
    pool = ThreadPoolExecutor(max_workers=workers)

    def eager(x, kind):
        x = np.ascontiguousarray(x, dtype=np.float32)
        dst = np.empty(gguf.quant_shape_to_byte_shape(x.shape, kind), dtype=np.uint8)
        width = x.shape[-1]
        rows = x.size // width
        chunk = max(1, 524288 // width)

        def part(first):
            n = min(chunk, rows - first)
            size = quant(kind.value, x.ctypes.data, dst.ctypes.data, first * width, n, width, None)
            if size != n * dst.shape[-1]:
                raise ValueError("Quantization size mismatch")

        if rows <= chunk:
            part(0)
        else:
            list(pool.map(part, range(0, rows, chunk)))
        return dst

    def lazy(kind):
        return gguf.LazyNumpyTensor._wrap_fn(
            lambda x: eager(x, kind),
            meta_noop=(np.uint8, lambda shape: gguf.quant_shape_to_byte_shape(shape, kind)),
        )

    wrappers = {k: lazy(k) for k in (Q.Q4_K, Q.Q6_K)}

    def dispatch(x, kind):
        if kind not in wrappers:
            return fallback(x, kind)
        if x.shape[-1] % 256:
            raise ValueError(f"Incompatible K-block tensor {x.shape}")
        return wrappers[kind](x) if isinstance(x, gguf.LazyNumpyTensor) else eager(x, kind)

    # Both parallel chunking and type IDs must reproduce the single-stream C
    # implementation, including a final incomplete chunk and all-zero row.
    probe = np.random.default_rng(730).standard_normal((1025, 1024), dtype=np.float32)
    probe[0] = 0
    errors = {}
    for kind in (Q.Q8_0, Q.Q6_K, Q.Q4_K):
        result = dispatch(probe, kind)
        reference = np.empty_like(result)
        ref = getattr(lib, f"quantize_row_{kind.name.lower().replace('_k', '_K')}_ref")
        ref.argtypes = [ptr, ptr, i64]
        ref.restype = None
        ref(probe.ctypes.data, reference.ctypes.data, probe.size)
        np.testing.assert_array_equal(result, reference)
        restored = gguf.quants.dequantize(result, kind)
        errors[kind.name] = float(np.sqrt(np.mean((probe - restored)**2)))
    if not 0 < errors["Q8_0"] < errors["Q6_K"] < errors["Q4_K"] < 0.2:
        raise ValueError(errors)
    gguf.quants.quantize = dispatch
    print("Native self-test passed", errors, flush=True)
    return errors


def mixed_copy(reader, out=None):
    """Replay the Phase I head on losslessly widened BF16 source values.

    E2 -> virtual E1 (hash only) checks the entire file against Phase I.
    E4 -> E5 copies the unchanged backbone bytes. Q4 weights are never decoded.
    """
    header = bytearray(reader.data[:reader.data_offset])
    data = []
    offset = 0
    for t in reader.tensors:
        kind = t.tensor_type
        raw = t.data
        if is_head(t.name):
            if kind != Q.F32:
                raise ValueError("A full precision head is required")
            if t.name == "decision.scorer_out.weight":
                kind = Q.BF16
            elif len(t.shape) > 1 and t.name != "token_types.weight":
                kind = Q.Q8_0
            if kind != Q.F32:
                # The original matrices were BF16, so casting to F32 must
                # have left every low half-word at zero.
                if np.any(raw.view(np.uint32) & 65535):
                    raise ValueError(f"Unexpected extra precision in {t.name}")
                raw = gguf.quants.quantize(raw, kind)
        # GGUF tensor descriptors end with a type and relative data offset.
        pos = t.field.offset + sum(p.nbytes for p in t.field.parts[:-2])
        if struct.unpack_from("<IQ", header, pos) != (t.tensor_type.value, t.data_offset - reader.data_offset):
            raise ValueError("Unsupported GGUF layout")
        struct.pack_into("<IQ", header, pos, kind.value, offset)
        padding = (-raw.nbytes) % reader.alignment
        data.append((raw, padding))
        offset += raw.nbytes + padding
    digest = hashlib.sha256()
    def emit(buf):
        digest.update(buf)
        if out is not None:
            out.write(buf)
    emit(header)
    for raw, pad in data:
        emit(memoryview(raw).cast("B"))
        if pad:
            emit(bytes(pad))
    return digest.hexdigest()


def describe(path, model, tests, lib_hash):
    r = gguf.GGUFReader(path)
    q = TARGET[model]
    validate({t.name: t.tensor_type for t in r.tensors}, q, model != "E5")
    if (r.get_field("qwen4exp.decision.type").contents() != "clef"
            or r.get_field("general.file_type").contents() != FTYPE[q].value
            or max(t.data_offset + t.n_bytes for t in r.tensors) > path.stat().st_size):
        raise ValueError("Inconsistent GGUF")
    result = dict(model=model, source=REVISION, engine=PIN, ggml_base_sha256=lib_hash,
                  bytes=path.stat().st_size, file_type=FTYPE[q].name, self_test_rmse=tests)
    with ThreadPoolExecutor(max_workers=5) as pool:
        digest = pool.submit(hashlib.sha256, r.data)
        groups = {}
        for group in ("head", "backbone"):
            tensors = [t for t in r.tensors if is_head(t.name) == (group == "head")]
            counts = Counter(t.tensor_type.name for t in tensors)
            groups[group] = dict(counts=dict(counts), bytes=sum(t.n_bytes for t in tensors))
            # Hash the groups independently, including names, types and shapes.
            def group_hash(ts):
                h = hashlib.sha256()
                for t in sorted(ts, key=lambda t:t.name):
                    h.update(json.dumps([t.name, t.tensor_type.name, t.shape.tolist()]).encode())
                    h.update(t.data)
                return h.hexdigest()
            groups[group]["sha256"] = pool.submit(group_hash, tensors)
        if model == "E2":
            result["reconstructed_E1"] = mixed_copy(r)
        for name, group in groups.items():
            group["sha256"] = group["sha256"].result()
            result[name] = group
        result["sha256"] = digest.result().hexdigest()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ggml-base", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--models", nargs="+", choices=tuple(TARGET), default=list(TARGET))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    tests = install_native(args.ggml_base, args.workers)
    if args.self_test:
        return
    if not args.source or not args.output:
        ap.error("--source and --output are required for conversion")
    lib_hash = hashlib.sha256(args.ggml_base.read_bytes()).hexdigest()
    p1.check_vocab(args.source)
    args.output.mkdir(exist_ok=True, parents=True)
    head = gguf.MODEL_TENSORS[gguf.MODEL_ARCH.CLEF]
    arch = Experiment.model_arch
    gguf.MODEL_TENSORS[arch] = gguf.MODEL_TENSORS[arch] + head[head.index(gguf.MODEL_TENSOR.TOKEN_TYPES):]
    for label in args.models:
        then = time.monotonic()
        final = args.output / f"{label}.gguf"
        temp = args.output / f"{label}.part"
        if final.exists() or temp.exists():
            raise FileExistsError(f"{label} already present")
        if label == "E5":
            source = gguf.GGUFReader(args.output / "E4.gguf")
            with temp.open("xb") as f:
                expected = mixed_copy(source, f)
            del source
        else:
            with torch.inference_mode():
                converter = Experiment(args.source, TARGET[label], temp)
                converter.write()
                del converter
        result = describe(temp, label, tests, lib_hash)
        if label == "E2" and result["reconstructed_E1"] != E1:
            raise ValueError(f"Phase I digest mismatch: {result}")
        if label == "E5" and result["sha256"] != expected:
            raise ValueError("Copy digest mismatch")
        for other, group in (("E2", "head"), ("E4", "backbone")):
            f = args.output / f"{other}.json"
            if f.exists() and ((label in ("E3", "E4") and other == "E2") or (label == "E5" and other == "E4")):
                if result[group] != json.loads(f.read_text())[group]:
                    raise ValueError(f"Mismatched {group} across {other} and {label}")
        temp.rename(final)
        result["elapsed_s"] = round(time.monotonic() - then, 2)
        final.with_suffix(".json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
        print("Complete", result, flush=True)


if __name__ == "__main__":
    main()
