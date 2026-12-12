"""Cross-check visible cases, counterfactuals and answer-channel invariants."""

from collections import Counter, defaultdict
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from random import Random
import argparse

from build import checked, difference, write_json


def fixed_surface(nodes):
    return [(n["key"], n["parents"], n["question"], n["options"]) for n in nodes]


def audit(g, trials=270):
    src = import_module("generators." + g[0])
    oracle = import_module("validators." + g[0])
    changed = Counter()
    coverage = defaultdict(set)
    labels = Counter()
    equal = Counter()
    by_node = Counter()
    inputs = Counter()
    twin_count = rename_count = edges = keys = 0
    support = defaultdict(set)
    by_level = defaultdict(Counter)
    spellings = defaultdict(set)
    same_prerequisites = 0
    surfaces_changed = Counter()
    view = Counter()
    for i in range(trials):
        level, noise = 1 + i % 3, i // 3 % 3

        def draw():
            return src.make(g, Random(f"iii/property/{g}/{i}"), level, noise)

        original = draw()
        assert draw() == original
        nodes = checked(g, src, oracle, original)
        t = {n["key"]: n for n in nodes}
        target = t["result"]["answer"]
        labels[target] += 1
        by_level[level][target] += 1
        keys += len(t)
        for k, n in t.items():
            spellings[(k, level, noise)].add((n["question"], tuple(sorted(n["options"]))))
            if k not in ("result", "topic"):
                if str(n["value"]) == n["answer"]:
                    view["direct"] += 1
                elif isinstance(n["value"], dict) and str(n["value"].get("answer")) == n["answer"]:
                    view["with_evidence"] += 1
                else:
                    view["transformed_or_annotated"] += 1
            inputs[k] += 1
            coverage[k].add(n["answer"])
            by_node[k] += 1
            equal[k] += int(n["answer"] == target)
            support[k].add(tuple(sorted(n["options"])))
            edges += len(n["parents"])
        edits = [("flip", src.mutate(g, deepcopy(original)))]
        if hasattr(src, "rename"):
            edits.append(("rename", src.rename(g, deepcopy(original))))
        for mode, case in edits:
            if case is None:
                continue
            diff = checked(g, src, oracle, case)
            assert fixed_surface(nodes) == fixed_surface(diff), (g, mode)
            assert src.paraphrase(g, case) == src.paraphrase(g, original)
            moved = {n["key"] for n in diff if n["answer"] != t[n["key"]]["answer"]}
            if mode == "flip":
                assert "result" in moved and difference(original, case) == 1
                changed.update(sorted(moved))
                same_prerequisites += int(not moved - {"topic", "result"})
                twin_count += 1
            else:
                assert not moved and case != original
                rename_count += 1
    assert len(labels) == 4 and twin_count > 0, (g, labels, twin_count)
    for (k, level, noise), forms in spellings.items():
        if len(forms) > 1:
            surfaces_changed[k] += 1
    return dict(
        trials=trials,
        keys=keys,
        edges=edges,
        labels=dict(labels),
        flips=twin_count,
        fixed_setting_surface_variation=surfaces_changed,
        unchanged_prerequisites=same_prerequisites,
        answer_views=view,
        labels_by_level=by_level,
        renames=rename_count,
        changed=dict(changed),
        support_sizes={k: len(v) for k, v in coverage.items()},
        option_sets={k: len(v) for k, v in support.items()},
        constant_nodes=[k for k, v in coverage.items() if len(v) == 1 and inputs[k] >= 10],
        same_as_anchor=[
            k for k in equal if k != "result" and equal[k] == by_node[k] and by_node[k] >= 10
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--families", default="ABCDEF")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    out = {}
    for f in a.families:
        for j in range(1, 3 if a.pilot else 11):
            g = f + f"{j:02}"
            v = out[g] = audit(g)
            print(
                g,
                v["labels"],
                v["flips"],
                v["constant_nodes"],
                v["same_as_anchor"],
                [k for k, x in v["option_sets"].items() if x > 1],
                flush=True,
            )
    write_json(a.out, out)
