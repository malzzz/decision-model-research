"""Jointly useful memories. Provenance and differences from local proposals in info."""
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, product
from common import node

info = {
    "E01": dict(name="Conditional custody witnesses", source="E01.json", status="repaired",
                review="Qwen4 design 1. Retain its same-node seal/time join and redundant proofs. "
                       "Fixed early positives and accidental filler matches biased the proposed set answer. "
                       "Use two target seals, match same-node and in-window marginals by pair swaps, "
                       "allow simultaneous scans explicitly, and count witnesses per seal as actual inputs.",
                validation="Index sealed times by seal and node, then range-read from each opening. "
                           "Compare every minimal scan pair and the entire key.",
                difficulty="One to three candidate pairs per seal, windows 3 to 1, separate decoy scans."),
    "E02": dict(name="Essential deposit memory", source="E01.json", status="repaired",
                review="Qwen4 design 2. Retain contribution filter, strict threshold, finite logs and "
                       "redundant proofs. I1 always passed the draft. Noise could be valid. Ask instead "
                       "which minimal proofs need one marked deposit. Astra added subset sums, the "
                       "four membership classes, and exhaustive proof annotation. Sample a proof class uniformly first.",
                validation="Brute force every subset of the target item and test deletion of each member. "
                           "Reconcile every minimal set with the reference and independently recompute gaps.",
                difficulty="Two to four other confirmed deposits, larger thresholds, independent decoy budget."),
}
_NODES = ["A", "B", "C", "D"]
_TAGS = ["hold", "alert", "flag", "review"]
_ITEMS = ["I1", "I2", "I3", "I4"]
_MEMBERSHIP = ["every proof", "some but not every proof", "no proof contains it", "no proof exists"]

_RULES = {
    "E01": "Each archived scan is [node,seal,time,status,tag]. Times are integers. Ignore tags and "
           "row order. For each of S1 and S2 there is one open scan. A sealed scan witnesses a breach "
           "if it has the same node and seal as that open scan and its time is in the inclusive interval "
           "[open time minus window, open time]. Equal times count. Any witness breaches that seal. "
           "Select the exact set of breached seals among S1 and S2.",
    "E02": "Archived logs are [item,kind,state,channel,amount,tag]. Row numbers start at 1. Use the "
           "item on the marked row. Only confirmed deposits by wire or card for that item contribute. "
           "Tags have no effect. A proof is an inclusion-minimal set of rows whose contributing amounts "
           "sum strictly above the threshold. Removing any member must destroy the proof. Count different "
           "row sets separately even if amounts coincide. If none exists choose 'no proof exists'. "
           "The other three classes require at least one proof.",
}
_ALT = {
    "E01": "Among S1 and S2, which seals have at least one qualifying pair of scans?",
    "E02": "Across the minimal sets proving that the marked item's limit was exceeded, how essential is the marked row?",
}


def rules(g):
    return _RULES[g]


def paraphrase(g, case):
    return _ALT[g]


@lru_cache(None)
def _amounts(level):
    # Uniform amounts gave only ~5% zero-membership proofs at level 3.
    # Partition the small amount domain by the two feasibility predicates.
    # Unlike the reference solver, directly enumerate subsets which the mark tips over.
    threshold = 3 + 2 * level
    groups = {(a, b): [] for a in (False, True) for b in (False, True)}
    for other in product(range(1, 5), repeat=level + 1):
        # A partial sum can fall short by at most four units if total >= threshold-3
        # and each next increment is at most four. This gives the gap an exact domain.
        if sum(other) < threshold - 3:
            continue
        sums = [sum(sub) for n in range(len(other)+1) for sub in combinations(other, n)]
        for amount in range(1, 5):
            pivotal = any(s <= threshold < s + amount for s in sums)
            groups[pivotal, sum(other) > threshold].append((amount, other))
    assert all(groups.values())
    return list(groups.values())


def make(g, rng, level, noise):
    tag = lambda: rng.choice(_TAGS)
    if g == "E01":
        w = 4 - level
        rows = []
        for seal in ("S1", "S2"):
            site, other = rng.sample(_NODES, 2)
            t = rng.randint(10, 29)
            rows.append([site, seal, t, "open", tag()])
            matches = rng.randint(1, level) if rng.randrange(2) else 0
            for j in range(level):
                early, late = (other, site) if j < matches else (site, other)
                rows.append([early, seal, t - w - rng.randint(1, 4), "sealed", tag()])
                rows.append([late, seal, t - rng.randint(0, w), "sealed", tag()])
        for _ in range(2 * noise):
            rows.append([rng.choice(_NODES), rng.choice(["S3", "S4"]), rng.randint(6, 29),
                         rng.choice(["sealed", "open"]), tag()])
        rng.shuffle(rows)
        return dict(window=w, scans=rows)
    if g == "E02":
        target = rng.choice(_ITEMS)
        def deposit(item, amount):
            return [item, "deposit", "confirmed", rng.choice(["wire", "card"]), amount, tag()]
        amount, amounts = rng.choice(rng.choice(_amounts(level)))
        marked = deposit(target, amount)
        threshold = 3 + 2 * level
        logs = [marked] + [deposit(target, a) for a in amounts]
        for _ in range(2 + noise * 2):
            row = deposit(target, rng.randint(1, 4))
            k = rng.randrange(4)
            row[k] = [rng.choice([i for i in _ITEMS if i != target]), "withdraw", "pending", "cash"][k]
            logs.append(row)
        rng.shuffle(logs)
        return dict(threshold=threshold, marked=next(i for i, l in enumerate(logs, 1) if l is marked), logs=logs)
    raise KeyError(g)


def _custody(c):
    graph, proofs, breaches = [], {}, []
    for seal in ("S1", "S2"):
        [(j, opening)] = [(i, x) for i, x in enumerate(c["scans"], 1) if x[1] == seal and x[3] == "open"]
        site = opening[0]
        graph.append(node("site" + seal, f"At which node was the {seal} open scan recorded?", _NODES, site))
        pairs = [[i, j] for i, a in enumerate(c["scans"], 1)
                 if a[3] == "sealed" and a[1] == seal and a[0] == site
                 and 0 <= opening[2] - a[2] <= c["window"]]
        proofs[seal] = pairs
        count = len(pairs)
        graph.append(node("count" + seal, f"How many sealed scans witness a breach of {seal}?",
                          range(4), count, ["site" + seal]))
        if count:
            breaches.append(seal)
    answer = " and ".join(breaches) or "neither"
    graph.append(node("result", "Which of the two monitored seals were breached?",
                      ["neither", "S1", "S2", "S1 and S2"], answer, ["countS1", "countS2"],
                      value=dict(answer=answer, witnesses=proofs)))
    graph.append(node("topic", "Which tag accompanies the first listed scan?", _TAGS, c["scans"][0][-1]))
    return graph


def _deposits(c):
    t, mark, rows = c["threshold"], c["marked"], c["logs"]
    target, *_, amount, _ = rows[mark - 1]
    eligible = {i: a for i, (item, kind, state, channel, a, _) in enumerate(rows, 1)
                if item == target and kind == "deposit" and state == "confirmed" and channel in ("wire", "card")}
    assert eligible[mark] == amount and 1 <= amount <= 4
    others = [i for i in eligible if i != mark]
    # A minimal proof includes the marked row iff some losing subset becomes a winner by adding it.
    reachable = {0}
    for i in others:
        reachable |= {s + eligible[i] for s in reachable}
    gap = t + 1 - max(s for s in reachable if s <= t)
    total = max(reachable)
    if total > t:
        label = _MEMBERSHIP[1 if gap <= amount else 2]
    else:
        label = _MEMBERSHIP[0 if gap <= amount else 3]
    proofs = []
    for k in range(1, len(eligible) + 1):
        for ids in combinations(eligible, k):
            if sum(eligible[i] for i in ids) > t and not any(set(s).issubset(ids) for s in proofs):
                proofs.append(list(ids))
    return [
        node("item", "Which item does the marked row concern?", _ITEMS, target),
        node("amount", "What amount does the marked row contribute?", range(1, 5), amount),
        node("total", "Where is the total contribution excluding the marked row relative to threshold T?",
             ["below T-1", "T-1", "T", "above T"],
             "above T" if total > t else "T" if total == t else "T-1" if total == t-1 else "below T-1",
             ["item"], value=total),
        node("gap", "Excluding the marked row, how many units short of exceeding the limit is the largest "
                    "attainable contribution at or below the threshold?",
             range(1, 5), gap, ["item"], value=gap),
        node("result", "Which description fits membership of the marked row in the set of proofs?",
             _MEMBERSHIP, label, ["amount", "total", "gap"], value=dict(answer=label, proofs=proofs)),
        node("topic", "What tag is on the first listed deposit, regardless of eligibility?",
             _TAGS, next(r[-1] for r in rows if r[1] == "deposit")),
    ]


def solve(g, case):
    return {"E01": _custody, "E02": _deposits}[g](case)


def mutate(g, case):
    def answer(c):
        return next(n["answer"] for n in solve(g, c) if n["key"] == "result")
    base = answer(case)
    if g == "E01":
        edits = [("scans", j, 0, site) for j, r in enumerate(case["scans"])
                 if r[3] == "open" and r[1] == "S1" for site in _NODES]
    else:
        edits = [("logs", j, 4, a) for j in range(len(case["logs"]))
                 for a in range(1, 5)]
    for key, j, col, new in edits:
        twin = deepcopy(case)
        twin[key][j][col] = new
        if g == "E02":
            mark, logs = twin["marked"], twin["logs"]
            item = logs[mark - 1][0]
            if sum(l[4] for ix, l in enumerate(logs, 1) if ix != mark and
                   l[:3] == [item, "deposit", "confirmed"] and l[3] != "cash") < twin["threshold"] - 3:
                continue
        if answer(twin) != base:
            return twin
    return None
