"""Select the fixed probability sample and the subsequent disjoint diagnostic panel.

Selection runs offline. The runner receives only projected SystemOne bodies.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parent / "phase3"
sys.path.insert(0, str(CORPUS))
from adapters import systemone

SPLITS = ("new_instances", "new_structures")
LETTERS = "ABCD"
POSITIONS = ("first", "last")
SOLO = "S0.solo"
JOINT = tuple(f"S{j}.common.{o}" for j in (1, 5) for o in POSITIONS)
CORE = (SOLO, *JOINT)
RANK_SEED = "III-B/BF16/20261212/"
FLOOR = 1e-12
HC = 0.90
FROZEN = ROOT / "manifest/bf_random.json"
TARGET = ROOT / "derived/bf_selection.json"
SCORED = ROOT / "derived/scored.jsonl.gz"
RAW = ROOT / "raw/bf16.jsonl"
REVISION = "0fe0dd34811ce7402715d7f37ea48ae3147394df"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def body_hash(record):
    return digest(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


def rows(splits):
    for split in splits:
        with (CORPUS / "canonical" / (split + ".jsonl")).open() as f:
            for row in map(json.loads, f):
                assert row["split"] == split and row["version"] == "1.0.0" and row["kind"] == "primary"
                yield row


def rank(row):
    return digest((RANK_SEED + row["id"]).encode())


def project(row, variant):
    schema = next(v for v in row["schemas"] if v["id"] == variant)
    req = systemone(row, schema)
    assert list(req) == ["state", "questions"]
    assert req["state"] == row["observation"]
    assert list(req["questions"]) == schema["wire_ids"]
    assert all(list(q["criteria"]) == list(LETTERS) for q in req["questions"].values())
    meta = dict(
        variant=variant,
        body=body_hash(req),
        tokens=schema["encoded"]["total"],
        token_sha256=schema["encoded"]["sha256"],
    )
    return meta, req


def entry(row, reason, value, variants=CORE):
    return dict(
        id=row["id"],
        family=row["family"],
        split=row["split"],
        generator=row["generator"],
        reason=reason,
        criterion=value,
        requests=[project(row, v)[0] for v in variants],
    )


def random_panel():
    strata = defaultdict(list)
    for row in rows(SPLITS):
        strata[row["split"], row["family"]].append(row)
    panel = []
    for split in SPLITS:
        for family in "ABCDEF":
            eligible = strata[split, family]
            assert len(eligible) == (80 if split == SPLITS[0] else 40)
            panel.extend(entry(r, "random", rank(r)) for r in sorted(eligible, key=rank)[:2])
    return panel


def smoke_panel():
    # Single upper-median development request selected by input length, without model outcomes.
    variant = "S1.common.last"
    dev = sorted(rows(("development",)), key=lambda r: (project(r, variant)[0]["tokens"], r["id"]))
    i = len(dev) // 2
    return [entry(dev[i], "smoke", i, (variant,))]


def validate_p(ps):
    assert len(ps) == 4 and all(0 <= x <= 1 and math.isfinite(x) for x in ps)
    assert abs(sum(ps) - 1) < 1e-5


def nll(ps, gold):
    return -math.log(max(FLOOR, ps[LETTERS.index(gold)]))


def winner(ps):
    return LETTERS[ps.index(max(ps))]


def scored(source=SCORED):
    got = defaultdict(dict)
    with gzip.open(source, "rt") as f:
        for s in map(json.loads, f):
            if s["kind"] != "primary" or s["variant"] not in CORE or s["split"] not in SPLITS:
                continue
            assert s["variant"] not in got[s["id"]]
            validate_p(s["p"])
            got[s["id"]][s["variant"]] = s
    assert len(got) == 720 and all(set(x) == set(CORE) for x in got.values())
    return got


def features(obs):
    probs = {c: obs[c]["p"] for c in CORE}
    gold = obs[SOLO]["gold"]
    diffs, confidence = [], []
    for pos in POSITIONS:
        a, b = probs["S1.common." + pos], probs["S5.common." + pos]
        diffs.append(nll(b, gold) - nll(a, gold))
        if winner(a) != winner(b):
            confidence.append(max(max(a), max(b)))
    shift = max(abs(x - y) for a, b in combinations(probs.values(), 2) for x, y in zip(a, b))
    return dict(
        reversal=max(confidence, default=0),
        gain=sum(diffs) / 2,
        movement=shift,
        length=max(v["tokens"] for v in obs.values()),
    )


def select_tail(stats, excluded):
    """Within one split take two observations per category in the listed order.

    No backfill by lowering a threshold. A reversal requires at least one changed
    top choice and a confident winner on either side, even on wrong/wrong flips.
    """
    categories = [
        ("high_confidence_reversal", "reversal", -1, lambda x: x >= HC),
        ("improvement", "gain", -1, lambda x: x > 0),
        ("regression", "gain", 1, lambda x: x < 0),
        ("stable", "movement", 1, lambda x: True),
        ("long", "length", -1, lambda x: True),
    ]
    chosen = {}
    for reason, k, order, eligible in categories:
        pool = [i for i, x in stats.items() if i not in excluded and i not in chosen and eligible(x[k])]
        for i in sorted(pool, key=lambda i: (order * stats[i][k], i))[:2]:
            chosen[i] = reason, stats[i][k]
    return chosen


def selection(data):
    frozen = json.loads(FROZEN.read_text())
    assert frozen == random_panel()
    excluded = {r["id"] for r in frozen}
    additional = []
    for split in SPLITS:
        cases = {r["id"]: r for r in rows((split,))}
        stats = {}
        for i, r in cases.items():
            for v, s in data[i].items():
                meta, _ = project(r, v)
                assert r["keys"]["x"] == s["gold"] and r["split"] == s["split"]
                assert (meta["body"], meta["tokens"]) == (s["body"], s["tokens"])
            stats[i] = features(data[i])
        picked = select_tail(stats, excluded)
        additional.extend(entry(cases[i], reason, value) for i, (reason, value) in picked.items())
    assert len(set(r["id"] for r in frozen + additional)) == len(frozen + additional)
    return frozen + additional


def write(path, data):
    txt = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text() == txt, f"Different manifest at {path}"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(txt)
    print(path.name, len(data), "observations", sum(len(r["requests"]) for r in data), "inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "select"])
    p.add_argument("--scored", type=Path, default=SCORED)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        write(args.out or FROZEN, random_panel())
    else:
        write(args.out or TARGET, selection(scored(args.scored)))
