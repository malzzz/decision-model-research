"""Outcome-free input checks and descriptive label shortcut diagnostics. No predictors."""

from collections import Counter, defaultdict
from itertools import combinations
import argparse
from pathlib import Path
from statistics import mean
from audit import rows
from build import write_json


def shifts(group, feature):
    """Fraction of feature variance associated with correct slot, unadjusted."""
    values = [feature(x) for x in group]
    base = mean(values)
    total = sum((x - base) ** 2 for x in values)
    by = defaultdict(list)
    for row, v in zip(group, values, strict=True):
        by[row["keys"]["x"]].append(v)
    return dict(
        means={k: round(mean(v), 3) for k, v in sorted(by.items())},
        eta2=round(sum(len(v) * (mean(v) - base) ** 2 for v in by.values()) / total, 6)
        if total
        else None,
    )


def paired(r):
    linked = {v["id"]: v for v in r["schemas"]}
    for a, b in combinations(("S1", "S2", "S4", "S5", "S8"), 2):
        for place in ("first", "last"):
            x = linked.get(f"{a}.{place}")
            y = linked.get(f"{b}.{place}")
            if x and y:
                yield a + "_" + b, x["encoded"], y["encoded"]


def diagnostics(path):
    primary = list(rows(path))
    matches = defaultdict(Counter)
    semantic = defaultdict(Counter)
    level_counts = defaultdict(Counter)
    crossings = Counter()
    surface = defaultdict(set)
    for r in primary:
        g = r["generator"]
        meaning = r["fields"]["x"]["choices"][r["keys"]["x"]]
        semantic[g][meaning] += 1
        level_counts[g][r["level"]] += 1
        surface[g].add(
            (r["fields"]["x"]["question"], tuple(sorted(r["fields"]["x"]["choices"].values())))
        )
        crossings[(g, r["level"], r["noise"])] += 1
        for key, x, y in paired(r):
            gap = abs(x["total"] - y["total"])
            h = matches[key]
            h["pairs"] += 1
            h["absolute_sum"] += gap
            h["max_gap"] = max(gap, h["max_gap"])
            h["same_length"] += int(gap == 0)
            h["same_spans"] += int(x["anchor"] == y["anchor"])
            h["both"] += int(gap == 0 and x["anchor"] == y["anchor"])
    for h in matches.values():
        h["mean_abs_gap"] = round(h.pop("absolute_sum") / h["pairs"], 3)
    # Number of counterfactuals in which at least one asked prerequisite moves.
    moved = Counter()
    index = {r["id"]: r for r in primary}
    for twin in rows(path, True):
        if twin["kind"] != "counterfactual":
            continue
        orig = index[twin["cluster"]]
        for v in orig["schemas"]:
            if "aligned_to" in v or v["position"] != "first" or v["condition"] == "S9":
                continue
            c = v["condition"]
            moved[c + "_eligible"] += 1
            moved[c + "_any_change"] += int(
                any(orig["keys"][k] != twin["keys"][k] for k in v["fields"] if k != "x")
            )
    return dict(
        length_by_slot=shifts(primary, lambda r: r["schemas"][0]["encoded"]["state"]),
        schema_by_slot=shifts(primary, lambda r: r["schemas"][0]["encoded"]["schema"]),
        exact_across_primary=matches,
        same_slot_as_independent=sum(r["keys"]["x"] == r["keys"]["independent"] for r in primary),
        same_slot_as_related=sum(r["keys"]["x"] == r["keys"]["related"] for r in primary),
        slot_by_case={
            k: Counter(r["keys"]["x"] for r in primary if r["labels"][0] == k) for k in ["P", "Q"]
        },
        within_design_majority_count=sum(max(v.values()) for v in semantic.values()),
        max_majority=max(max(v.values()) for v in semantic.values()),
        meanings_per_design=Counter(len(v) for v in semantic.values()),
        distinct_target_surfaces={g: len(v) for g, v in surface.items()},
        level_noise_cells=len(crossings),
        levels_per_design=level_counts,
        counterfactual_changes=moved,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out")
    a = parser.parse_args()
    write_json(a.out, diagnostics(a.corpus))
