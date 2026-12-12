"""Independent evidence checks using only the rendered data."""
from collections import defaultdict
from bisect import bisect_left, bisect_right


def custody(c):
    sealed = defaultdict(list)
    open_scans = {}
    for ix, (loc, seal, t, status, _) in enumerate(c["scans"], 1):
        if seal not in ("S1", "S2"):
            continue
        if status == "open":
            assert seal not in open_scans
            open_scans[seal] = (t, loc, ix)
        else:
            assert status == "sealed"
            sealed[loc, seal].append((t, ix))
    assert open_scans.keys() == {"S1", "S2"}
    pairs, answers = {}, {}
    for seal, (t, loc, ix) in sorted(open_scans.items()):
        events = sorted(sealed[loc, seal])
        lo = bisect_left(events, (t - c["window"],))
        hi = bisect_right(events, (t, len(c["scans"])))
        pairs[seal] = sorted([x, ix] for _, x in events[lo:hi])
        answers["site" + seal] = loc
        answers["count" + seal] = hi - lo
    answers["result"] = {(False, False): "neither", (True, False): "S1", (False, True): "S2",
                         (True, True): "S1 and S2"}[bool(pairs["S1"]), bool(pairs["S2"])]
    answers["topic"] = c["scans"][0][4]
    return answers, pairs


def deposits(c):
    t, rows, m = c["threshold"], c["logs"], c["marked"]
    target = rows[m - 1][0]
    weights = {}
    for j, row in enumerate(rows, 1):
        if row[0] != target or row[1:3] != ["deposit", "confirmed"] or row[3] == "cash":
            continue
        assert row[3] in ("wire", "card") and row[4] > 0
        weights[j] = row[4]
    assert m in weights
    proofs = []
    losing_max = total = 0
    ids = list(weights)
    for bits in range(1 << len(ids)):
        group = [j for i, j in enumerate(ids) if bits & (1 << i)]
        n = sum(weights[j] for j in group)
        if n > t and max(n - weights[j] for j in group) <= t:
            proofs.append(group)
        if m not in group:
            total = max(total, n)
            if n <= t:
                losing_max = max(n, losing_max)
    using = sum(m in s for s in proofs)
    if not proofs:
        verdict = "no proof exists"
    elif using == 0:
        verdict = "no proof contains it"
    elif using == len(proofs):
        verdict = "every proof"
    else:
        verdict = "some but not every proof"
    answers = dict(item=target, amount=weights[m],
                   total=["below T-1", "T-1", "T", "above T"][min(3, max(0, total - t + 2))],
                   gap=t + 1 - losing_max, result=verdict,
                   topic=[r[5] for r in rows if r[1] == "deposit"][0])
    return answers, sorted(proofs, key=lambda s: (len(s), s)), total, t + 1 - losing_max


def check(g, case):
    return {"E01": custody, "E02": deposits}[g](case)[0]


def check_values(g, case, trace):
    """Compare the exact evidence sets kept off the wire."""
    values = {x["key"]: x["value"] for x in trace}
    if g == "E01":
        answers, pairs = custody(case)
        assert values["result"] == dict(answer=answers["result"], witnesses=pairs)
    elif g == "E02":
        answers, proofs, total, gap = deposits(case)
        assert values["result"] == dict(answer=answers["result"], proofs=proofs)
        assert (values["total"], values["gap"]) == (total, gap)
