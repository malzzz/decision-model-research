"""Deterministic split, selection and allocation. No response inputs."""

from collections import defaultdict
from selection import CORE, NATIVE, MORE, both, digest, variants, pilot_ids


def blocks(data, out):
    prim = [r for r in data.values() if r["kind"] == "primary"]

    def project(rows, vs):
        return [(r["id"], v) for r in rows for v in vs if v in variants(r)]

    excluded = set(pilot_ids(data))
    out["dev"] = project(
        (r for r in prim if r["split"] == "development" and r["id"] not in excluded), CORE
    )
    if len(prim) == 480:
        return out
    out["core"] = project((r for r in prim if r["split"] != "development"), CORE)
    out["native"] = project(prim, NATIVE)
    groups = defaultdict(list)
    for r in prim:
        groups[r["split"], r["generator"]].append(r)

    def sample(rows):
        size = {"development": 2, "new_instances": 4, "new_structures": 8}[rows[0]["split"]]
        return sorted(rows, key=lambda r: digest(("B2-rank-16/" + r["id"]).encode()))[:size]

    out["graph"] = project(
        [r for rows in groups.values() for r in sample(rows)], MORE + both("S9-S6", "S9-S7")
    )
    pairs = [r for r in data.values() if r["kind"] == "counterfactual"]
    out["twins"] = project(pairs, CORE + both("S2.common", "S4.common")) + project(
        [data[r["cluster"]] for r in pairs], both("S2.common", "S4.common")
    )
    out["naming"] = project((r for r in data.values() if r["kind"] == "naming"), CORE)
    return out
