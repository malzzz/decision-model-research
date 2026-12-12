"""Development properties shared by synthetic accounting and semantic traces."""

import json
import random
from importlib import import_module


def leaf_edits(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(leaf_edits(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        assert len(a) == len(b)
        return sum(leaf_edits(m, n) for m, n in zip(a, b))
    return int(a != b)


def certify(module, verify, g, case):
    """Reconstruct every question key from visible inputs in scrambled key order."""
    wire = json.dumps(case, sort_keys=True, allow_nan=False)
    observed = json.loads(wire)
    assert observed == case
    oracle = {k: str(v) for k, v in verify(g, observed).items()}
    assert observed == case
    nodes = module.solve(g, observed)
    assert observed == case and nodes == module.solve(g, case)
    import_module(verify.__module__).check_values(g, case, nodes)
    assert {n["key"]: n["answer"] for n in nodes} == oracle, (g, case, nodes, oracle)
    assert module.paraphrase(g, case) != next(n["question"] for n in nodes if n["key"] == "result")
    parents = {}
    for n in nodes:
        assert len(set(n["options"])) == 4
        assert n["options"].count(n["answer"]) == 1
        assert n["key"] not in parents
        assert set(n["parents"]) <= parents.keys()
        parents[n["key"]] = set(n["parents"])
    assert not parents["topic"]
    support = {"result"}
    for k in reversed(parents):
        if k in support:
            support.update(parents[k])
    assert support == parents.keys() - {"topic"}
    return oracle, [(n["question"], n["options"]) for n in nodes]


def exercise(module, verify, g):
    labels = set()
    twins = 0
    for i in range(180):
        level, noise = 1 + i % 3, i // 3 % 3
        seed = "synthetic-ledger-check-%s-%d" % (g, i)
        case = module.make(g, random.Random(seed), level, noise)
        original = json.dumps(case)
        answers, fields = certify(module, verify, g, case)
        labels.add(answers["result"])
        if g.startswith("D"):
            named = module.rename(g, case)
            assert named != case
            assert certify(module, verify, g, named) == (answers, fields)
        twin = module.mutate(g, case)
        if twin is not None:
            assert leaf_edits(case, twin) == 1
            changed, variant = certify(module, verify, g, twin)
            assert changed["result"] != answers["result"]
            assert fields == variant
            twins += 1
        assert json.dumps(case) == original
        assert module.make(g, random.Random(seed), level, noise) == case
    assert len(labels) == 4, (g, labels)
    assert twins, g
    return twins
