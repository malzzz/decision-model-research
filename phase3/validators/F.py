"""Belief adjudication via materialized coverage and reverse program interpretation."""


def ledger(c):
    target = c["target"]
    claims = {r[0]: r for r in c["entries"]}
    assert len(claims) == len(c["entries"])
    horizon = next(t for t in reversed(range(9)) if any(r[2] == t and r[1] == target for r in claims.values()))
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
            if sign == "+" and bi-ai != bj-aj:
                return bi-ai > bj-aj
            if ti != tj:
                return ti > tj
            return bi-ai > bj-aj or (bi-ai == bj-aj and i > j)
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
            if q[5] == "-" and (q[2] > p[2] or (q[2] == p[2] and q[4]-q[3] > p[4]-p[3])):
                verdict = "negative override"
    early = [i for i, r in claims.items() if r[2] in (0, 1, 2)]
    return dict(latest=horizon, pos=wins["+"], neg=wins["-"], result=verdict,
                topic=len(early) if len(early) < 3 else "3 or more")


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
            erased.update(range(start, i+1))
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
    old = tuple(first[t[3]] < n-2 for t in steps[-2:])
    what = {(True, False): "first only", (True, True): "both",
            (False, False): "neither", (False, True): "second only"}[old]
    reports = [s[0] for s in steps].count("report")
    return dict(saved=at(n-2), used=what, middle=at(n-1), result=at(n),
                topic=reports if reports <= 2 else "3 or more")


def check(g, case):
    return {"F01": ledger, "F02": history}[g](case)
