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
    answers["result"] = {
        (False, False): "neither",
        (True, False): "S1",
        (False, True): "S2",
        (True, True): "S1 and S2",
    }[bool(pairs["S1"]), bool(pairs["S2"])]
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
    answers = dict(
        item=target,
        amount=weights[m],
        total=["below T-1", "T-1", "T", "above T"][min(3, max(0, total - t + 2))],
        gap=t + 1 - losing_max,
        result=verdict,
        topic=[r[5] for r in rows if r[1] == "deposit"][0],
    )
    return answers, sorted(proofs, key=lambda s: (len(s), s)), total, t + 1 - losing_max


_extra = {}


def check(g, case):
    if g in _extra:
        return _extra[g](case)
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
    elif g == "E05":
        assert {k: v["paths"] for k, v in values.items() if k != "topic"} == backwards(case)[1]
    elif g == "E09":
        for k, p in budget(case)[1].items():
            assert values[k] == p
    elif g == "E10":
        assert values["result"] == fragments(case)[1]
    elif g == "E08":
        _, before, after = latch(case)
        assert values["proofs"] == dict(answer=len(after), before=before, after=after)
    elif g == "E06":
        assert values["result"]["subsequences"] == filters(case)[1]


def relay(c):
    result, subjects = {}, []
    for k, group in c.items():
        table = group["origins"]
        layers = []
        for remap in reversed(group["relays"]):
            assert sorted(remap) == [1, 2, 3, 4]
            layers.insert(0, table)
            table = [table[t - 1] for t in remap]
        hits = []
        for attr, card in group["notes"]:
            if attr != group["wanted"]:
                continue
            name = table[card - 1]
            hits.append(name)
            key = k + str(len(hits))
            result[key] = name
            for i, layer in enumerate(layers, 1):
                result[key + "step" + str(i)] = layer.index(name) + 1
        assert len(hits) == len(set(hits)) == 2
        subjects.append(set(hits))
    (result["result"],) = set.intersection(*subjects)
    result["topic"] = c["west"]["origins"][0]
    return result


def gates(c):
    answers = dict(result="none", topic=c["gates"][0][1])
    allowed = {1, 2, 3}
    for j, e, a, *sides in c["payloads"]:
        if (e, a) != (c["entity"], c["attribute"]):
            continue
        failures = set()
        for h, requirements in enumerate(sides):
            for gid, bit in requirements:
                [gate] = [x for x in c["gates"] if x[0] == gid]
                if gate[3] == bit or gate[1] != e or gate[2] != a:
                    failures.add(h)
                    allowed.discard(j)
        answers[f"gate{j}"] = (
            "both"
            if not failures
            else "neither"
            if len(failures) == 2
            else "left only"
            if 1 in failures
            else "right only"
        )
    for x in (3, 2, 1):
        if x in allowed:
            answers["result"] = x
    return answers


_extra.update(E03=relay, E04=gates)


def backwards(c):
    def walk(t, destination):
        if t == 0:
            return [[]] if destination == "Start" else []
        valid = []
        alias = {x: y for y, x in c["aliases"].items()}
        for i, (tick, src, dst, code, op, cl) in enumerate(c["rows"], 1):
            if dst != destination or t != tick or t not in range(op, cl + 1):
                continue
            if alias.get(code, code) == c["signal"]:
                valid += [p + [i] for p in walk(t - 1, src)]
        return sorted(valid)

    result, sets = {"topic": c["rows"][0][0]}, {}
    for t in range(1, c["ticks"] + 1):
        key = "result" if t == c["ticks"] else f"tick{t}"
        paths = {dst: walk(t, dst) for dst in ("Lake", "Hill")}
        sets[key] = paths
        result[key] = " and ".join(dst for dst in paths if paths[dst]) or "neither"
    return result, sets


def filters(c):
    words = ["XIL", "XIM", "VIL", "VIM"]
    # X/M and V/L guards exchange exactly the states with that matching end.
    perms = {
        ("X", "suffix"): [1, 0, 2, 3],
        ("V", "suffix"): [0, 1, 3, 2],
        ("L", "prefix"): [2, 1, 0, 3],
        ("M", "prefix"): [0, 3, 2, 1],
    }
    edits = [perms.get(tuple(r), range(4)) for r in c["rows"]]

    def run(mask):
        i = words.index(c["start"])
        for j, perm in enumerate(edits):
            if mask & 1 << j:
                i = perm[i]
        return words[i]

    eligible = [i for i, r in enumerate(c["rows"], 1) if tuple(r) in perms]
    result = {f"step{j}": run((1 << i) - 1) for j, i in enumerate(eligible[:-1], 1)}
    result["result"] = run((1 << len(edits)) - 1)
    result["topic"] = [0, 1, 2, "3 or more"][min(3, sum(r[1] != "suffix" for r in c["rows"]))]
    good = [b for b in range(1 << len(edits)) if run(b) == result["result"]]
    sets = [
        [j + 1 for j in range(len(edits)) if b & 1 << j]
        for b in good
        if not any(a != b and a & b == a for a in good)
    ]
    return result, sorted(sets, key=lambda x: (len(x), x))


_extra.update(E05=lambda c: backwards(c)[0], E06=lambda c: filters(c)[0])


def tags(c):
    from itertools import permutations

    rows = [r for r in c["memories"] if r[1] == "tag"]

    def compatible(skipped):
        return [
            seq
            for seq in permutations(["ash", "elm", "fir", "oak"])
            if all((seq[r[0] - 1] in r[3]) == (r[2] == "allow") for r in rows if r is not skipped)
        ]

    [answer] = compatible(None)
    for row in rows:
        assert len({p[-1] for p in compatible(row)}) > 1
    return dict(
        row1=answer[0], row2=answer[1], row3=answer[2], result=answer[3], topic=c["memories"][0][-1][0]
    )


def latch(c):
    # The generator's three chains have disjoint interiors and are directed from Source
    # to Target in storage. Evaluate each chain as simultaneous equations on its bits.
    from itertools import product

    rows = c["rows"]

    def paths(omit):
        proofs, possible, probe = [], {0, 1}, {0, 1}
        trusted = {i: (a, b, op) for i, (a, b, op) in enumerate(rows, 1) if op != "guess" and i != omit}
        for i, (a, b, _) in trusted.items():
            if a != "Source":
                continue
            chain = [i]
            while b != "Target":
                next_edges = [k for k, (u, v, op) in trusted.items() if u == b]
                if not next_edges:
                    break
                [j] = next_edges
                chain.append(j)
                b = trusted[j][1]
            if b != "Target":
                continue
            solutions = []
            for values in product([0, 1], repeat=len(chain)):
                bits = (c["source_bit"],) + values
                if all(
                    (bits[k] == bits[k + 1]) == (trusted[j][2] == "same") for k, j in enumerate(chain)
                ):
                    solutions.append(values)
            [solution] = solutions
            possible &= {solution[-1]}
            proofs.append(sorted(chain))
            if trusted[i][1] == c["probe"]:
                probe &= {solution[0]}
        return sorted(proofs), possible, probe

    before, bits, probe = paths(None)
    after, states, _ = paths(c["marked"])
    [initial] = bits
    result = str(initial) + (" still known" if len(states) == 1 else " now unknown")
    [first] = probe
    n = [r[2] for r in rows].count("opposite")
    return (
        dict(
            result=result,
            pair=f"{first}{initial}",
            proofs=len(after),
            topic=min(n, 3) if n < 3 else "3 or more",
        ),
        before,
        after,
    )


_extra.update(E07=tags, E08=lambda c: latch(c)[0])


def budget(c):
    paths = {}

    def walk(u, cost, ids):
        for i, src, dst, w, token in c["shards"]:
            if src != u:
                continue
            if dst != "End":
                walk(dst, cost + w, ids + [i])
            else:
                assert u not in paths
                paths[u] = dict(cost=cost + w, ids=ids + [i], token=token)

    walk("Start", 0, [])
    answers = {}
    for site, p in paths.items():
        spare = c["budget"] - p["cost"]
        answers[site] = (
            "above"
            if spare < 0
            else "equal"
            if spare == 0
            else "1 below"
            if spare == 1
            else "at least 2 below"
        )
    choices = sorted(
        (p["cost"], p["ids"], k, p["token"]) for k, p in paths.items() if p["cost"] <= c["budget"]
    )
    answers["selected"], answers["result"] = choices[0][-2:] if choices else ("none", "none")
    n = [r[-1] for r in c["shards"]].count("elm")
    answers["topic"] = n if n < 4 else "4 or more"
    return answers, paths


def fragments(c):
    bins = defaultdict(dict)
    for idx, val in c["fragments"]:
        bins[idx & 3][idx] = val
    key = c["tag"] & 3
    table = bins[key]
    indices = sorted(table)

    def symbol(rows):
        return sum(1 << bit for bit in range(2) if sum((table[j] >> bit) & 1 for j in rows) % 2)

    total = symbol(indices)
    keep = []
    for b in range(1 << len(indices)):
        subset = [idx for j, idx in enumerate(indices) if b & 1 << j]
        if symbol(subset) == total:
            keep.append(subset)
    minimal = [s for s in keep if not any(set(x) < set(s) for x in keep)]
    result = dict(key=key, topic=c["fragments"][0][1], result=total)
    for i, idx in enumerate(indices, 1):
        result[f"fragment{i}"] = table[idx]
    return result, dict(answer=total, active=indices, subsets=sorted(minimal, key=lambda s: (len(s), s)))


_extra.update(E09=lambda c: budget(c)[0], E10=lambda c: fragments(c)[0])
