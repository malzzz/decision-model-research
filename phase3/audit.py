"""Inspect canonical JSONL, including question order, projection and token controls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from adapters import neutral, qwen, systemone
from build import decode, write_json
from schemas import graph


def rows(path, controls=False):
    for f in sorted(path.glob("*.jsonl")):
        if f.stem.endswith("_controls") == controls:
            with f.open() as stream:
                yield from map(json.loads, stream)


def describe(items):
    data = sorted(items)
    size = len(data)
    return dict(
        min=data[0],
        p50=data[(size - 1) // 2],
        p95=data[(95 * size - 1) // 100],
        max=data[-1],
        mean=round(sum(data) / size, 2),
    )


def verify(r):
    assert decode(r["observation"]) == r["state"]
    assert r["validation"] == "passed"
    nodes, depth, dist = graph(r["trace"][0])
    assert r["depth"] == depth["result"]
    assert r["state"]["cases"]["P"] != r["state"]["cases"]["Q"]
    for key, f in r["fields"].items():
        role = r["roles"][key]
        assert len(set(f["choices"].values())) == 4 and list(f["choices"]) == list("ABCD")
        selected = f["choices"][r["keys"][key]]
        if role["case"] is not None:
            n = next(n for n in r["trace"][role["case"]] if n["key"] == role["node"])
            assert selected == n["answer"] and set(f["choices"].values()) == set(n["options"])
        else:
            assert selected == r["state"]["stamps"][int(key.split("_")[-1]) - 1]
    lookup = {v["id"]: v for v in r["schemas"]}
    assert len(lookup) == len(r["schemas"])
    assert set(v["condition"] for v in lookup.values()) | r["inapplicable"].keys() == {
        f"S{i}" for i in range(10)
    }
    anchor = systemone(r, "S0.solo")["questions"]["x"]
    for v in lookup.values():
        body = systemone(r, v)
        public = neutral(r, v)
        assert body["state"] == public["observation"] == r["observation"]
        assert list(body["questions"]) == v["wire_ids"]
        assert body["questions"]["x"] == anchor
        assert [f["id"] for f in public["questions"]] == v["wire_ids"]
        assert json.loads(qwen(r, v)["messages"][0]["content"].split("\n", 1)[1]) == public
        assert qwen(r, v, "high")["messages"] == qwen(r, v)["messages"]
        loc = v["position"]
        assert v["fields"][0 if loc == "first" else -1] == "x"
        c = v["condition"]
        aux = [k for k in v["fields"] if k != "x"]
        if c == "S0":
            assert not aux
        if c == "S1":
            assert len(aux) == 1 and dist[aux[0]] == 1
        if c == "S2":
            assert len(aux) == 1 and dist[aux[0]] == max(dist.values()) >= 2
        if c in ("S3", "S6", "S7"):
            assert set(aux) == dist.keys() - {"result"}
        if c in ("S6", "S7"):
            ordered = aux if c == "S6" else aux[::-1]
            assert all(ordered.index(p) < ordered.index(k) for k in aux for p in nodes[k]["parents"])
        if c in ("S4", "S5", "S8"):
            assert aux == [{"S4": "related", "S5": "independent", "S8": "again"}[c]]
        if c == "S9":
            ref = lookup[v["matched_to"]]
            assert v["wire_ids"] == ref["wire_ids"]
            assert v["delta_tokens"] == v["encoded"]["total"] - ref["encoded"]["total"]
            assert v["spans_equal"] == (v["encoded"]["anchor"] == ref["encoded"]["anchor"])
        elif c != "S0":
            if "aligned_to" in v:
                ref = lookup[v["aligned_to"]]
                assert v["offset_tokens"] == v["encoded"]["total"] - ref["encoded"]["total"]
                assert v["same_anchor"] == (v["encoded"]["anchor"] == ref["encoded"]["anchor"])
            inverse = lookup[v["id"].rsplit(".", 1)[0] + "." + ("first" if loc == "last" else "last")]
            assert v["encoded"]["total"] == inverse["encoded"]["total"]
        if "duplicate_of" in v:
            assert body == systemone(r, lookup[v["duplicate_of"]])


def summarize(rs):
    variants = [v for r in rs for v in r["schemas"]]
    controls = [v for v in variants if v["condition"] == "S9"]
    linked = [v for v in variants if "aligned_to" in v and v["id"] != v["aligned_to"]]
    return dict(
        rows=len(rs),
        aligned_comparisons=len(linked),
        aligned_exact=sum(v["offset_tokens"] == 0 and v["same_anchor"] for v in linked),
        aligned_offsets=Counter(v["offset_tokens"] for v in linked),
        slots=Counter(r["keys"]["x"] for r in rs),
        levels=Counter(r["level"] for r in rs),
        noise=Counter(r["noise"] for r in rs),
        depths=Counter(r["depth"] for r in rs),
        splits=Counter(r["split"] for r in rs),
        state_tokens=describe(r["schemas"][0]["encoded"]["state"] for r in rs),
        schema_tokens=describe(v["encoded"]["schema"] for v in variants),
        total_tokens=describe(v["encoded"]["total"] for v in variants),
        conditions=Counter(v["condition"] for v in variants),
        unavailable=Counter(k for r in rs for k in r["inapplicable"]),
        order=Counter(v["position"] for v in variants),
        roles=Counter(n["relation"] for r in rs for n in r["roles"].values()),
        paired_controls=len(controls),
        exact=sum(v["delta_tokens"] == 0 and v["spans_equal"] for v in controls),
        delta_tokens=Counter(v["delta_tokens"] for v in controls),
        requests=len(variants),
        repeat_requests=sum("duplicate_of" in v for v in variants),
        checked_nodes=sum(len(t) for r in rs for t in r["trace"]),
    )


def run(path):
    prim = list(rows(path))
    others = list(rows(path, True))
    idx = {r["id"]: r for r in prim}
    assert len(set(r["id"] for r in prim + others)) == len(prim) + len(others)
    for r in prim + others:
        verify(r)
        if r["kind"] == "primary":
            continue
        b = idx[r["cluster"]]
        assert b["split"] == r["split"] and b["fields"] == r["fields"]
        assert (b["keys"]["x"] != r["keys"]["x"]) == (r["kind"] == "counterfactual")

    def groups(key):
        groups = defaultdict(list)
        for r in prim:
            groups[r[key]].append(r)
        return {k: summarize(v) for k, v in groups.items()}

    by_gen = groups("generator")
    for g, d in by_gen.items():
        d["meanings"] = Counter(
            r["fields"]["x"]["choices"][r["keys"]["x"]] for r in prim if r["generator"] == g
        )
    result = dict(
        primary=summarize(prim),
        by_family=groups("family"),
        by_split=groups("split"),
        by_generator=by_gen,
        controls=Counter(r["kind"] for r in others),
        supplemental=summarize(others),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = run(args.root)
    write_json(args.output, result)
    print(result["primary"], result["controls"])
