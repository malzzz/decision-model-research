"""Lexical semantic majority and missing-evidence diagnostics; no fitting on held-out labels."""

from collections import Counter, defaultdict
from math import log
from statistics import mean
from selection import read, save, corpus


def scores(p, g):
    return dict(
        accuracy=int(p.index(max(p)) == g),
        nll=-log(max(1e-12, p[g])),
        brier=sum((v - int(k == g)) ** 2 for k, v in enumerate(p)),
        p_gold=p[g],
    )


def summary(metrics):
    return dict(n=len(metrics), **{k: mean(x[k] for x in metrics) for k in metrics[0]})


def run(path):
    rows = list(read(path))
    primary = [x for x in rows if x["kind"] == "primary"]
    obs = corpus(all(x["split"] == "development" for x in primary))
    dev = defaultdict(Counter)

    def anchor(r):
        return list(r["fields"]["x"]["choices"].values())

    def gold(r):
        return "ABCD".index(r["keys"]["x"])

    for r in obs.values():
        if r["kind"] == "primary" and r["split"] == "development":
            dev[r["generator"]][anchor(r)[gold(r)]] += 1
    uniform = dict(accuracy=0.25, nll=log(4), brier=0.75, p_gold=0.25)
    out = dict(uniform=uniform, dev_counts=dev, structure_fallback=uniform)
    eligible = [r for r in obs.values() if r["kind"] == "primary" and r["split"] == "new_instances"]
    if eligible:
        hard = []
        smooth = []
        for r in eligible:
            opts = anchor(r)
            d = dev[r["generator"]]
            assert sum(d.values()) == 10 and set(d) <= set(opts)
            selected = min(opts, key=lambda v: (-d[v], v))
            # A tied plurality is resolved by lexical meaning, not by the slot.
            hard.append(scores([int(x == selected) for x in opts], gold(r)))
            p = [(d[x] + 1) / 14 for x in opts]
            s = scores(p, gold(r))
            s["accuracy"] = hard[-1]["accuracy"]
            smooth.append(s)
        out.update(new_instances_hard=summary(hard), new_instances_laplace=summary(smooth))
    pilot = {r["id"] for r in primary if r["variant"] == "rules"}
    assert len(pilot) == 36
    out["ablations"] = {
        v: summary(
            [
                scores(x["p"], "ABCD".index(x["gold"]))
                for x in primary
                if x["variant"] == v and x["id"] in pilot
            ]
        )
        for v in ("S0.solo", "rules", "empty")
    }
    save("derived/baselines.json", out)
    print(out["ablations"])


if __name__ == "__main__":
    run("derived/scored.jsonl.gz")
