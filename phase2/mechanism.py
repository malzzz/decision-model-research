"""Text-only, single-observation Clef-2 BF16 localization. No training or generation.

Input JSONL rows: id, condition, anchor, map (option ID -> canonical ID), gold,
record ({state,questions}). Each distinct id may include a C0 anchor alone.
See instrument.md for interpretation and intervention limits.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
import transformers
from transformers import Qwen4MoeForConditionalGeneration


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(ids):
    h = 14695981039346656037
    for byte in struct.pack('<%dI' % len(ids), *ids):
        h = (h ^ byte) * 1099511628211 % (1 << 64)
    return '%016x' % h


def compare(a, b):
    assert a.shape == b.shape
    x, y = a.float().flatten(), b.float().flatten()
    d = x - y
    return dict(exact=torch.equal(x, y), max_abs=float(d.abs().max()),
                rel_l2=float(d.norm() / y.norm().clamp_min(1e-12)),
                cosine=float(torch.nn.functional.cosine_similarity(x, y, dim=0)))


def distances(old, ids, features):
    before, vectors = old
    prefix = next((i for i, (x, y) in enumerate(zip(before, ids)) if x != y), min(len(before), len(ids)))
    return dict(common_tokens=prefix, identical_ids=(before == ids),
                stages={key: compare(t, vectors[key]) for key, t in features.items()})


def prediction(values, labels):
    z = values.float()
    assert len(z) == len(labels) == len(set(labels)) and torch.isfinite(z).all()
    return dict(pred=labels[int(z.argmax())], logits=dict(zip(labels, z.tolist())),
                probs=dict(zip(labels, z.softmax(-1).tolist())))


def instrument(stack, head, enc, index, canon, features):
    """Hooks on the unmodified reference head. Save only aligned anchor rows."""
    q = enc.questions[index]
    start = sum(len(it.option_ids) for it in enc.questions[:index])
    order = [canon.index(k) for k in sorted(canon)]

    def hook(module, name, select):
        def save(_module, inputs, output):
            features[name] = select(inputs, output).clone()
        stack.callback(module.register_forward_hook(save).remove)

    hook(head.hidden_norm, 'anchor_norm_mean',
         lambda _, o: o[0, slice(*q.question_span)].mean(0))
    hook(head.hidden_norm, 'option_norm_means', lambda _, o:
         torch.stack([o[0, slice(*q.option_spans[i])].mean(0) for i in order]))
    for i, layer in enumerate(head.evidence_layers):
        hook(layer, f'option_route_{i}', lambda _, o: o[0, [start + j for j in order]])
    hook(head.layers[0], 'field_input', lambda x, _: x[0][0, index])
    for i, layer in enumerate(head.layers):
        hook(layer, f'field_layer_{i}', lambda _, o: o[0, index])
    hook(head.field_norm, 'field_final', lambda _, o: o[index])


def mask_fields(stack, head, n, index, isolate):
    """Keep full field shape. Eliminate only other fields as keys for the anchor."""
    mask = torch.zeros((n, n), dtype=torch.bool)
    if isolate:
        mask[index, :] = True
        mask[index, index] = False

    def rewrite(_module, args, kwargs):
        assert kwargs.get('tgt_mask') is None
        return args, dict(kwargs, tgt_mask=mask)

    for layer in head.layers:
        stack.callback(layer.register_forward_pre_hook(rewrite, with_kwargs=True).remove)


def run(args):
    path = args.model.resolve()
    rows = [json.loads(l) for l in args.input.read_text().splitlines() if l.strip()]
    assert rows and len(set((r['id'], r['condition']) for r in rows)) == len(rows)
    assert not args.output.exists(), args.output
    expected = {
        'joint_schema_model.py': '3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e',
        'tokenizer-compat/tokenizer.json': 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
        'joint_head.safetensors': 'c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55',
    }
    for name, h in expected.items():
        if digest(path / name) != h:
            raise ValueError(f'Unexpected {name}')
    sys.path.insert(0, str(path))
    import joint_schema_model as ref
    vocab = Tokenizer.from_file(str(path / 'tokenizer-compat/tokenizer.json'))

    def tokenize(s, add_special_tokens=False):
        return SimpleNamespace(input_ids=vocab.encode(s, add_special_tokens=add_special_tokens).ids)

    prefix = tokenize(f'<|im_start|>system\n{ref.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n').input_ids
    suffix = tokenize('\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:').input_ids
    versions = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                    threads=torch.get_num_threads(), input_sha256=digest(args.input))
    print(versions, flush=True)
    head = ref.JointSchemaHead(**json.loads((path / 'joint_head_config.json').read_text()))
    head.load_state_dict(load_file(path / 'joint_head.safetensors'), strict=True)
    head.to(torch.bfloat16).eval().requires_grad_(False)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        use_kernels=False, output_loading_info=True, experts_implementation='eager')
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')), info
    model.eval().requires_grad_(False)
    output_weight = model.get_output_embeddings().weight
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['id']].append((i, row))

    def score(hidden, batch, enc):
        return head(hidden, batch['input_ids'], batch['attention_mask'], [enc], output_weight)[0]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), args.output.open('x') as out:
        for obs, group in groups.items():
            # Compute the stand-alone anchor first so that suffix swaps stay within an observation.
            baseline, prior, complete = None, {}, {}
            for num, row in sorted(group, key=lambda item: item[1]['condition'] != 'C0'):
                condition, record, key = row['condition'], row['record'], row['anchor']
                state = tokenize(ref.render(record['state'])).input_ids
                enc = ref.encode_record(tokenize, record)
                ids = enc.input_ids
                state_end, tail = len(prefix) + len(state), len(ids) - len(suffix)
                assert list(ids[:state_end]) == prefix + state and list(ids[tail:]) == suffix
                assert record['state'] == group[0][1]['record']['state']
                batch = ref.collate_records([enc], 248044, torch.device('cpu'))
                index = next(i for i, q in enumerate(enc.questions) if q.question_id == key)
                q = enc.questions[index]
                canon = [row.get('map', {}).get(k, k) for k in q.option_ids]
                assert row['gold'] in canon
                output = model.model.language_model(input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'], use_cache=False, return_dict=True)
                h = output.last_hidden_state
                f = dict(state=h[0, len(prefix):state_end].clone(),
                         anchor_mean=h[0, slice(*q.question_span)].mean(0),
                         terminal=h[0, -1].clone())
                with ExitStack() as stack:
                    instrument(stack, head, enc, index, canon, f)
                    full = score(h, batch, enc)
                ordinary = prediction(full[index], canon)
                all_logits = {it.question_id: prediction(z, list(it.option_ids))
                              for it, z in zip(enc.questions, full)}
                interventions = {}
                for isolated, name in [(False, 'mask_sham'), (True, 'mask_fields')]:
                    with ExitStack() as stack:
                        mask_fields(stack, head, len(enc.questions), index, isolated)
                        interventions[name] = prediction(score(h, batch, enc)[index], canon)
                # Remove only the auxiliary span metadata. The full prompt is still visible as memory.
                single = replace(enc, questions=(q,))
                interventions['solo_full_memory'] = prediction(score(h, batch, single)[0], canon)
                if condition == 'C0':
                    assert index == 0 and len(enc.questions) == 1
                    baseline = (enc, batch, h.clone(), tail, canon)
                elif baseline is not None:
                    enc0, batch0, h0, tail0, labels0 = baseline
                    assert set(labels0) == set(canon)
                    # Changing the terminal row affects both memory and the direct global pathway.
                    modified = h.clone()
                    modified[0, -1] = h0[0, -1]
                    interventions['solo_c0_terminal'] = prediction(score(modified, batch, single)[0], canon)
                    if index == 0 and ids[:tail0] == enc0.input_ids[:tail0] and q == enc0.questions[0] and canon == labels0:
                        # Equal token IDs through the first field. Hold its hidden states fixed and
                        # remove all auxiliary memory rows, retaining or restoring the suffix.
                        for name, end in [('prefix_live_suffix', h[:, tail:]), ('prefix_c0_suffix', h0[:, tail0:])]:
                            hybrid = torch.cat([h[:, :tail0], end], dim=1)
                            assert hybrid.shape == h0.shape
                            interventions[name] = prediction(score(hybrid, batch0, enc0)[0], canon)
                comparisons = {k: distances(old, ids, f) for k, old in prior.items()}
                prior[condition] = (ids, f)
                result = dict(id=obs, condition=condition, anchor=key, gold=row['gold'], family=row.get('family'),
                    position=index, tokens=len(ids), state_tokens=len(state), token_hash=fingerprint(ids),
                    state_hash=fingerprint(state), anchor_span=q.question_span, versions=versions,
                    full=ordinary, all_fields=all_logits, interventions=interventions, comparisons=comparisons,
                    input_index=num)
                complete[num] = result
                print(obs, condition, ordinary['pred'], ordinary['probs'], flush=True)
            for i in sorted(complete):
                print(json.dumps(complete[i], allow_nan=False, separators=(',', ':')), file=out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('clef-2'))
    run(parser.parse_args())
