"""Run Cloudflare's original BF16 implementation on Linux CPU. No API server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import struct
import sys
from time import perf_counter
from types import SimpleNamespace

from bf_panel import (
    ROOT,
    REVISION,
    SPLITS,
    RAW,
    TARGET,
    LETTERS,
    digest,
    project,
    rows,
    scored,
    selection,
    smoke_panel,
    validate_p,
)


SOURCE = ROOT.parent / "source.sha256"
PIN = {
    "joint_schema_model.py": "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e",
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "joint_head_config.json": "3502f367ebca9a2d1f670d9bae1fea20e9bfd3b699107ad0906b0324de2c0e1a",
    "tokenizer-compat/tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
}
WEIGHT_MANIFEST = "17399508bb5e7686efa5192a2f468be32662a6be0bd9b17944c81f10263121e7"


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_model(path):
    assert digest(SOURCE.read_bytes()) == WEIGHT_MANIFEST
    weights = {}
    for line in SOURCE.read_text().splitlines():
        checksum, name = line.split()
        weights[Path(name).name] = checksum
    assert len(weights) == 34
    assert set(weights) == {f.name for f in path.glob("*.safetensors")}

    def check(item):
        name, expected = item
        with (path / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(name)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, (PIN | weights).items()))


def fnv(packed):
    h = 14695981039346656037
    for byte in packed:
        h = ((h ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{h:016x}"


def validated_work(panel, splits):
    selected = {o["id"]: o for o in panel}
    cases = {r["id"]: r for r in rows(splits) if r["id"] in selected}
    seen = set()
    for o in panel:
        for request in o["requests"]:
            meta, record = project(cases[o["id"]], request["variant"])
            assert request == meta
            assert request["body"] not in seen
            seen.add(request["body"])
            yield dict(id=o["id"], reason=o["reason"], **request), record


def run(args):
    start = perf_counter()
    if args.mode == "smoke":
        panel = smoke_panel()
        splits = ("development",)
        output = args.out or ROOT / "preflight/bf_smoke.jsonl"
    else:
        panel = json.loads(TARGET.read_text())
        assert panel == selection(scored(args.scored))
        splits = SPLITS
        output = args.out or RAW
    work = list(validated_work(panel, splits))
    past = {}
    if output.exists():
        # An interrupted run can resume only if the stored prefix matches the locked requests.
        if not args.resume:
            raise FileExistsError(output)
        for i, line in enumerate(output.read_text().splitlines()):
            r = json.loads(line)
            assert all(r[k] == v for k, v in work[i][0].items())
            assert r["revision"] == REVISION and r["weights_sha256"] == WEIGHT_MANIFEST
            assert r["body"] not in past
            past[r["body"]] = r
    path = args.model.resolve()
    print(now(), "checking sources", flush=True)
    verify_model(path)
    verified = perf_counter()
    print(now(), "verified", round(verified - start, 2), "s", flush=True)
    import torch, transformers, safetensors, tokenizers
    from safetensors.torch import load_file
    from transformers import Qwen4MoeForConditionalGeneration

    assert torch.__version__ == "2.6.0+cu124" and transformers.__version__ == "5.27.0"
    assert safetensors.__version__ == "0.8.0" and tokenizers.__version__ == "0.23.3"
    torch.set_num_threads(24)
    sys.path.insert(0, str(path))
    from joint_schema_model import ClefModel, JointSchemaHead, encode_record, collate_records

    tokenizer = tokenizers.Tokenizer.from_file(str(path / "tokenizer-compat/tokenizer.json"))

    def encode(text, add_special_tokens=False):
        return SimpleNamespace(
            input_ids=tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        )

    head = JointSchemaHead(**json.loads((path / "joint_head_config.json").read_text()))
    head.load_state_dict(load_file(path / "joint_head.safetensors"), strict=True)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        output_loading_info=True,
        experts_implementation="eager",
    )
    assert not any(
        info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")
    )
    clef = ClefModel(model, head.to(torch.bfloat16)).eval().requires_grad_(False)
    assert all(p.device.type == "cpu" for p in clef.parameters())
    loaded = perf_counter()
    print(now(), "ready", round(loaded - verified, 2), "s", flush=True)
    meta = dict(
        revision=REVISION,
        weights_sha256=WEIGHT_MANIFEST,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        threads=torch.get_num_threads(),
        device="cpu",
        tokenizers=tokenizers.__version__,
        safetensors=safetensors.__version__,
        verify_seconds=round(verified - start, 4),
        load_seconds=round(loaded - verified, 4),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), output.open("a" if args.resume else "x") as out:
        for i, (key, record) in enumerate(work):
            if key["body"] in past:
                continue
            before = now()
            t0 = perf_counter()
            enc = encode_record(encode, record, max_length=4096)
            packed = struct.pack(f"<{len(enc.input_ids)}I", *enc.input_ids)
            assert len(enc.input_ids) == key["tokens"] and digest(packed) == key["token_sha256"]
            assert [q.question_id for q in enc.questions] == list(record["questions"])
            batch = collate_records([enc], 248044, torch.device("cpu"))
            assert batch["attention_mask"].all() and batch["input_ids"].tolist() == [list(enc.input_ids)]
            t1 = perf_counter()
            logits = clef(batch)[0]
            probabilities, scores = {}, {}
            for q, logit in zip(enc.questions, logits, strict=True):
                assert list(q.option_ids) == list(LETTERS) and torch.isfinite(logit).all()
                ps = logit.float().softmax(-1).tolist()
                validate_p(ps)
                probabilities[q.question_id] = dict(zip(q.option_ids, ps, strict=True))
                scores[q.question_id] = logit.float().tolist()
            end = perf_counter()
            row = dict(
                **key,
                **meta,
                start=before,
                end=now(),
                encode_s=round(t1 - t0, 5),
                forward_s=round(end - t1, 5),
                token_hash=fnv(packed),
                logits=scores,
                probabilities=probabilities,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
            print(
                now(), i + 1, "/", len(work), key["tokens"], "tokens", round(end - t1, 3), "s", flush=True
            )
    print(now(), "complete", round(perf_counter() - start, 2), "s")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "run"])
    p.add_argument("model", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--scored", type=Path, default=ROOT / "derived/scored.jsonl.gz")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
