"""Belief adjudication via materialized coverage and reverse program interpretation."""


def ledger(c):
    target = c["target"]
    claims = {r[0]: r for r in c["entries"]}
    assert len(claims) == len(c["entries"])
    horizon = next(
        t for t in reversed(range(9)) if any(r[2] == t and r[1] == target for r in claims.values())
    )
    by_tick = [[] for _ in range(12)]
    for i, p, time, a, b, sign in c["entries"]:
        assert 0 <= a < b <= 12
        if p == target and time != horizon:
            for j in range(a, b):
                by_tick[j].append(i)
    live = by_tick[c["event"]]
    wins = {}
    for sign in "+-":
        ids = [i for i in live if claims[i][5] == sign]

        def dominates(i, j):
            ti, ai, bi = claims[i][2:5]
            tj, aj, bj = claims[j][2:5]
            if sign == "+" and bi - ai != bj - aj:
                return bi - ai > bj - aj
            if ti != tj:
                return ti > tj
            return bi - ai > bj - aj or (bi - ai == bj - aj and i > j)

        surviving = [i for i in ids if not any(dominates(j, i) for j in ids)]
        assert len(surviving) == int(bool(ids))
        wins[sign] = surviving[0] if ids else "none"
    if not live:
        verdict = "insufficient"
    elif wins["+"] == "none":
        verdict = "negative alone"
    else:
        p = claims[wins["+"]]
        verdict = "affirmed"
        for j in live:
            q = claims[j]
            if q[5] == "-" and (q[2] > p[2] or (q[2] == p[2] and q[4] - q[3] > p[4] - p[3])):
                verdict = "negative override"
    early = [i for i, r in claims.items() if r[2] in (0, 1, 2)]
    return dict(
        latest=horizon,
        pos=wins["+"],
        neg=wins["-"],
        result=verdict,
        topic=len(early) if len(early) < 3 else "3 or more",
    )


def history(c):
    steps, target = c["steps"], c["target"]
    first = {}
    erased = set()
    stack = []
    for i, op in enumerate(steps):
        if op[0] == "assert":
            first.setdefault(op[3], i)
        elif op[0] == "save":
            stack.append((op[1], i))
        elif op[0] == "restore":
            name, start = stack.pop()
            assert name == op[1]
            erased.update(range(start, i + 1))
    assert not stack

    def at(stop):
        for i in reversed(range(stop)):
            op, atom, *data = steps[i]
            if i in erased or atom != target:
                continue
            if op == "retract":
                break
            if op == "assert" and first[data[1]] == i:
                return "negative" if data[0] == "-" else "positive assertion"
            if op == "report" and data[1] != "low":
                return "negative" if data[0] == "-" else "positive report"
        return "insufficient"

    n = len(steps)
    old = tuple(first[t[3]] < n - 2 for t in steps[-2:])
    what = {
        (True, False): "first only",
        (True, True): "both",
        (False, False): "neither",
        (False, True): "second only",
    }[old]
    reports = [s[0] for s in steps].count("report")
    return dict(
        saved=at(n - 2),
        used=what,
        middle=at(n - 1),
        result=at(n),
        topic=reports if reports <= 2 else "3 or more",
    )


_extra = {}


def check(g, case):
    if g in _extra:
        return _extra[g](case)
    return {"F01": ledger, "F02": history}[g](case)


def witnesses(c):
    result, votes = {}, []
    total = 0
    for i, s in enumerate(c["sources"], 1):
        total += s["w"]
        ballot = "none"
        for tick, h in sorted(s["reports"]):
            if tick <= c["cutoff"]:
                ballot = h
        if c["cutoff"] >= s["flag"]:
            ballot = "none"
        result[f"w{i}"] = ballot
        if ballot != "none":
            votes += [ballot] * s["w"]
    a, b, d = [votes.count(k) for k in ("H1", "H2", "H3")]
    for h in ("H1", "H2", "H3"):
        n = votes.count(h)
        result[h] = "0" if n == 0 else "1-2" if n <= 2 else "3-4" if n < 5 else "5 or more"
    result["result"] = (
        "insufficient"
        if not votes
        else "rejected"
        if b > a or d > a
        else "tied"
        if a in (b, d)
        else "rejected"
        if 2 * a < total
        else "accepted"
    )
    t = c["sources"][0]["reports"][0][0]
    result["topic"] = "1-2" if t < 3 else "3-4" if t < 5 else "5-6" if t < 7 else "7 or later"
    return result


def exclusion(c):
    latest = {}
    for at, k, v in sorted(c["evidence"]):
        if at <= c["cutoff"]:
            latest[k] = v
    answers, full = {}, set()
    for cause, ids in c["conditions"].items():
        values = [latest.get(k, "missing") for k in ids]
        for n, v in enumerate(values, 1):
            answers[cause + str(n)] = v
        missing = len(ids) - values.count("true")
        if not missing:
            full.add(cause)
            answers[cause] = "complete"
        elif "false" in values:
            answers[cause] = "eliminated"
        else:
            answers[cause] = ("one" if missing == 1 else "multiple") + " unknown and no false"
    key = c["target"]
    verdict = "eliminated" if answers[key] == "eliminated" else "insufficient"
    if key in full:
        verdict = "tied" if full - {key} else "accepted"
    n = [r[2] for r in c["evidence"]].count("withdrawn")
    answers.update(result=verdict, topic=[0, 1, 2, "3 or more"][min(n, 3)])
    return answers


_extra.update(F03=witnesses, F04=exclusion)


def closure(c):
    from itertools import combinations

    def subsets(names):
        names = sorted(names)
        for k in range(len(names) + 1):
            for subset in combinations(names, k):
                yield set(subset)

    roots = set(c["roots"])
    clauses = [(a, set(req)) for a, rules in c["support"].items() for req in rules]
    before = set.intersection(
        *(
            roots | extras
            for extras in subsets(c["support"])
            if all(a in extras or not req <= (roots | extras) for a, req in clauses)
        )
    )
    survivor = roots - {c["withdrawn"]}
    after = set.union(
        *(
            survivor | extras
            for extras in subsets(before - roots)
            if extras <= {a for a, req in clauses if req <= survivor | extras}
        )
    )

    def chosen(atoms):
        return " and ".join(sorted(atoms & {"X", "Y"})) or "neither"

    return (
        dict(
            roots=" and ".join(sorted(roots)),
            retained=next(iter(survivor)),
            pre=chosen(before),
            result=chosen(after),
            topic=len(c["support"]["X"]),
        ),
        before,
        after,
    )


def regime(c):
    tables = {
        "AND": [[0, 0, 0], [0, 1, 0], [0, 0, 2]],
        "OR": [[0, 1, 2], [1, 1, 0], [2, 0, 2]],
        "XOR": [[0, 1, 2], [1, 0, 0], [2, 0, 0]],
    }
    active = {k for k, initial in c["initial"].items() if (initial + c["flips"].count(k)) % 2}
    args = [v if set(f) <= active else "inactive" for f, v in c["inputs"]]
    result = {f"base{i}": val for i, val in enumerate(args, 1)}
    value = args[0]
    for i, x in enumerate(args[1:], 1):
        key = "result" if i == len(args) - 1 else f"op{i}"
        if x == "inactive" or value == "inactive":
            value = "inactive"
        else:
            value = tables[c["ops"][i - 1]][value][x]
        result[key] = value
    n = list(c["initial"].values()).count(1)
    result["topic"] = [0, 1, 2, "3 or more"][min(3, n)]
    return result


def check_values(g, case, trace):
    if g == "F09":
        values = {n["key"]: n["value"] for n in trace}
        _, pairs, valid = corroboration(case)
        assert values["result"]["proofs"] == pairs
        assert all(values[k] == v for k, v in valid.items())
    if g == "F08":
        values = {n["key"]: n["value"] for n in trace}
        _, net, gross = repeated(case)
        assert values["gross"] == gross and values["result"]["net"] == net
    if g == "F05":
        values = {n["key"]: n["value"] for n in trace}
        _, before, after = closure(case)
        assert sorted(before) == values["pre"] and sorted(after) == values["result"]
    if g == "F03":
        effective = witnesses(case)
        for n in trace:
            if n["key"] in ("H1", "H2", "H3"):
                assert n["value"] == sum(
                    s["w"] for i, s in enumerate(case["sources"], 1) if effective[f"w{i}"] == n["key"]
                )


_extra.update(F05=lambda c: closure(c)[0], F06=regime)


def corrected(c):
    _, a, va, b, vb = max(f for f in c["filings"] if f[0] <= c["cutoff"])
    result, live = {"left": a, "right": b}, []
    for label, k, val in (("leftedit", a, va), ("rightedit", b, vb)):
        patches = [(tick, x) for tick, i, x in c["patches"] if i == k and tick <= c["cutoff"]]
        if any(x == "withdraw" for t, x in patches):
            result[label] = "withdrawn"
        else:
            result[label] = "corrected to " + max(patches)[1] if patches else "as filed"
            live.append(max(patches)[1] if patches else val)
    result["result"] = (
        "conflict" if "true" in live and "false" in live else live[0] if live else "unknown"
    )
    count = [p[2] for p in c["patches"]].count("withdraw")
    result["topic"] = count if count <= 2 else "3 or more"
    return result


def repeated(c):
    delivered = set(c["delivered"])
    net = 0
    for i in delivered:
        [record] = [x for x in c["claims"] if x[0] == i]
        if record[1] != c["target"]:
            continue
        w = 0 if record[3] == "retract" else record[2] if record[3] == "keep" else record[4]
        net += w
        if c["delivered"].count(i) > 1:
            twice, discount = i, w
    gross = net + discount
    verdict = (
        "balanced" if net == 0 else "insufficient" if abs(net) <= 2 else "reject" if net < 0 else "accept"
    )
    band = (
        "above 2" if gross > 2 else "0 to 2" if gross >= 0 else "-2 to -1" if gross >= -2 else "below -2"
    )
    return (
        dict(twice=twice, discount=discount, gross=band, result=verdict, topic=c["claims"][0][-1]),
        net,
        gross,
    )


_extra.update(F07=corrected, F08=lambda c: repeated(c)[0])


def corroboration(c):
    from itertools import combinations

    claims = ("Cedar", "Maple")
    answers, sets = {"topic": c["observations"][0][1]}, {}
    valid = {}
    for k in claims:
        ids = [
            i
            for i, (t, s, claim) in enumerate(c["observations"], 1)
            if 0 <= c["T"] - t <= c["window"] and claim == k
        ]
        groups = {i: c["lineage"][c["observations"][i - 1][1]] for i in ids}
        sets[k] = [[a, b] for a, b in combinations(ids, 2) if groups[a] != groups[b]]
        answers["valid" + k] = len(ids)
        answers[k] = len(set(groups.values()))
        valid["valid" + k] = dict(answer=len(ids), rows=ids)
    answers["result"] = (
        "Cedar and Maple"
        if all(sets.values())
        else "Cedar"
        if sets["Cedar"]
        else "Maple"
        if sets["Maple"]
        else "neither"
    )
    return answers, sets, valid


def timing(c):
    ticks = {"support": [], "defeat": []}
    for t, k, op, delay in c["rows"]:
        if k != c["target"]:
            continue
        time = t if op == "support" else t + delay
        if time <= c["query"]:
            ticks[op].append(time)
    first = min(ticks["support"], default="none")
    last = max(ticks["support"], default="none")
    final = max(ticks["defeat"], default="none")
    if first == "none":
        label = "unsupported"
    elif final == "none" or final < first:
        label = "uninterrupted"
    else:
        label = "reinstated" if last > final else "defeated"
    topic = [r[0] for r in c["rows"]].count(1)
    return dict(
        first=first, last=last, defeat=final, result=label, topic=topic if topic <= 2 else "3 or more"
    )


_extra.update(F09=lambda c: corroboration(c)[0], F10=timing)
