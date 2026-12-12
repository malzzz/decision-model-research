"""Alternative checks on the disclosed execution evidence only."""

from collections import defaultdict


def _flow(c):
    participants = c["participants"]
    owners = participants + [c["collector"]]
    assert len(set(owners)) == 4
    rows = [row for f in c["frames"] for row in f["leaves"]]
    assert all(src in owners and dst in owners and src != dst and q > 0 for src, dst, t, q in rows)
    for asset in {t for _, _, t, _ in rows}:
        net = {
            u: sum(q for s, d, t, q in rows if d == u and t == asset)
            - sum(q for s, d, t, q in rows if s == u and t == asset)
            for u in owners
        }
        assert not sum(net.values())
        if asset == c["focus"]:
            focus = net
    q = [focus[u] for u in participants]
    fee = focus[c["collector"]]
    assert 0 <= fee <= 3
    balance = sum((v > 0) - (v < 0) for v in q)
    counts = (
        "both counts zero"
        if not any(q)
        else "equal positive counts"
        if not balance
        else "more payers"
        if balance < 0
        else "more gainers"
    )
    if fee:
        action = "fee-bearing"
    elif min(q) == 0 or 0 in q:
        action = "rebalance"
    elif sorted(q)[1] > 0:
        action = "distribution"
    else:
        action = "collection"
    topic = (
        "collector"
        if rows[0][0] == c["collector"]
        else f"participant {participants.index(rows[0][0]) + 1}"
    )
    return dict(
        {
            "net" + str(i): "loss"
            if x < 0
            else "flat"
            if x == 0
            else "gain of one"
            if x == 1
            else "gain of at least two"
            for i, x in enumerate(q, 1)
        },
        sink=fee,
        counts=counts,
        result=action,
        topic=topic,
    )


def _events(c):
    reserve = c["reserve"]
    book = defaultdict(lambda: defaultdict(int))
    for u, t, d in c["log"]:
        assert u != reserve and d
        book[t][u] += d
        book[t][reserve] -= d
    for balances in book.values():
        assert sum(balances.values()) == 0
    a, b = [book[t][reserve] for t in c["pool_assets"]]
    truth = {
        "swap": a * b < 0,
        "transfer": a == b == 0,
        "withdrawal": a + b < 0 and max(a, b) <= 0,
        "deposit": a + b > 0 and min(a, b) >= 0,
    }
    (action,) = [k for k, v in truth.items() if v]
    return dict(
        reserve1=a,
        reserve2=b,
        result=action,
        topic=", ".join("debit" if d < 0 else "credit" for u, t, d in c["log"][:2]),
    )


_CHECK = {"D01": _flow, "D02": _events}


def check(g, case):
    return _CHECK[g](case)


def check_values(g, case, trace):
    """Audit the stored exact intermediates behind the displayed categories."""
    if g in {"D05", "D06", "D09", "D10"}:
        expected = _CHECK[g](case, exact=True)
        assert {n["key"]: str(n["value"]) for n in trace} == {k: str(v) for k, v in expected.items()}
    if g == "D01":
        keyed = {n["key"]: n["value"] for n in trace}
        for i, actor in enumerate(case["participants"], 1):
            exact = sum(
                q * ((v == actor) - (u == actor))
                for frame in case["frames"]
                for u, v, t, q in frame["leaves"]
                if t == case["focus"]
            )
            assert keyed["net" + str(i)] == exact


def _claim(c):
    last, before, count = "none", 0, 0
    at = defaultdict(list)
    for t, a, k, q in c["events"]:
        at[t].append((k, q))
    for tick in range(1, c["T"] + 1):
        for code, quantity in at[tick]:
            if code in c["attest_codes"] and quantity > 1:
                count += 1
        if c["signal_code"] in [k for k, q in at[tick]]:
            last = tick
            before = count
    met = before >= c["quorum"]
    active = c["T"] < c["deadline"] and count < c["quorum"]
    (stage,) = [
        s
        for s, cond in [
            ("awaiting", count == 0),
            ("finalized", met),
            ("open", count and active),
            ("escalated", count and not met and not active),
        ]
        if cond
    ]
    who = {k: i for i, k in enumerate(c["actors"], 1)}
    return dict(last=last, prior=before, count=count, result=stage, topic=who[c["events"][0][1]])


def _history(c):
    tree = defaultdict(list)
    leaves = {}
    for k, p, rs in c["frames"]:
        tree[p].append(k)
        assert k not in leaves
        leaves[k] = rs

    def collect(root):
        todo, seen = [root], set()
        while todo:
            v = todo.pop()
            assert v not in seen
            seen.add(v)
            todo.extend(tree[v])
        return seen

    assert collect(None) == set(leaves) | {None}
    rows = sorted(row for v in collect(c["target"]) for row in leaves[v])
    assert len(rows) == 3 and len({r[0] for r in rows}) == 3
    controlled = set(c["controlled"])
    out = {}
    text = ""
    for i, (_, u, v) in enumerate(rows, 1):
        assert u != v
        sym = (
            "I"
            if {u, v} <= controlled
            else "X"
            if not {u, v} & controlled
            else "R"
            if v in controlled
            else "S"
        )
        text += sym
        out["symbol" + str(i)] = sym
    scores = []
    for i, (name, s) in enumerate(c["references"], 1):
        score = sum(s[j] == text[j] for j in range(3))
        out["error" + str(i)] = 3 - score
        scores.append((score, -i, name))
    return dict(out, result=max(scores)[2], topic=sum(map(len, leaves.values())) - 3)


_CHECK.update(D03=_claim, D04=_history)


def _bucket(n, exact):
    return n if exact or n < 3 else "3 or more"


def _path(c, exact=False):
    children = defaultdict(list)
    for frame in c["frames"]:
        children[frame[1]].append(frame)
    assert len(children[None]) == 1
    queue = [(None, [])]
    seen = set()
    while queue:
        p, history = queue.pop()
        for row in children[p]:
            k = row[0]
            assert k not in seen
            seen.add(k)
            queue.append((k, history + [row]))
            if k == c["sink"]:
                transfers = history + [row]
    assert len(seen) == len(c["frames"])
    active = [row for row in transfers if row[2]]
    balances = {"L": 0, "E": 0}
    entering = leaving = 0
    for k, p, q, a, b in active:
        balances[a] -= q
        balances[b] += q
        if a != b:
            if a == "E":
                leaving += q
            else:
                entering += q
    assert sum(balances.values()) == 0
    kind = "route" if len(active) >= 2 else "settle"
    if balances["L"]:
        kind = "stake" if balances["L"] < 0 else "redeem"
    return dict(
        active=_bucket(len(active), exact),
        enter=_bucket(entering, exact),
        leave=_bucket(leaving, exact),
        result=kind,
        topic=len(seen) - len(transfers),
    )


def _schedule(c, exact=False):
    deltas = {}
    violations = 0
    for actor, grant, legs in c["frames"]:
        if actor == c["target"]:
            for tick, asset in legs:
                assert tick not in deltas and asset in c["assets"]
                violations += int(grant >= tick)
                deltas[tick] = 1 if asset == c["assets"][1] else -1
    positions = [
        c["opening"][0] + sum(v for t, v in deltas.items() if t <= end) for end in sorted(deltas)
    ]
    bad = sum(x < 0 or x > sum(c["opening"]) for x in positions)
    distance = abs(sum(deltas.values()))
    label = "equivalent to a single net exchange" if distance else "round trip"
    if bad:
        label = "insufficient"
    if violations:
        label = "order failure"
    return dict(
        early=_bucket(violations, exact),
        negative=_bucket(bad, exact),
        distance=_bucket(distance, exact),
        result=label,
        topic=len(c["frames"]) - sum(a == c["target"] for a, *_ in c["frames"]),
    )


_CHECK.update(D05=_path, D06=_schedule)


def _reconcile(c):
    accounts = defaultdict(lambda: defaultdict(int))
    debits = defaultdict(int)
    outside = 0
    for path, k, t, u, v, q in c["rows"]:
        if path[: len(c["target"])] != c["target"]:
            outside += 1
            continue
        if k == c["kinds"]["transfer"]:
            accounts[t][u] -= q
            accounts[t][v] += q
            assert not (u not in c["controlled"] and v in c["controlled"])
        if k == c["kinds"]["debit"] and u in c["controlled"] and v not in c["controlled"]:
            debits[t] += q
    out = {}
    differences = []
    for i, t in enumerate(c["assets"], 1):
        assert sum(accounts[t].values()) == 0
        sent = -sum(accounts[t][k] for k in c["controlled"])
        out["moving" + str(i)] = sent
        out["book" + str(i)] = debits[t]
        differences.append(sent - debits[t])
    if min(differences) < 0 < max(differences):
        label = "both"
    elif max(differences) > 0:
        label = "unbooked movement only"
    elif min(differences) < 0:
        label = "unsupported books only"
    else:
        label = "neither"
    return dict(out, result=label, topic=outside)


def _mirrors(c):
    remaining = c["reports"][:]
    for p, t, q in c["ledger"]:
        partner = [p, t, -q]
        if partner in remaining:
            remaining.remove(partner)
    scores = {}
    for p in c["partners"]:
        gained = {asset for k, asset, q in remaining if k == p and q > 0}
        lost = {asset for k, asset, q in remaining if k == p and q < 0}
        scores[p] = len([1 for x, y in c["pairs"] if x in gained and y in lost])
    winner = next(k for k in c["priority"] if scores[k] == max(scores.values()))
    out = {"complete" + str(i): scores[k] for i, k in enumerate(c["partners"], 1)}
    return dict(out, result=1 + c["partners"].index(winner), topic=len(c["ledger"]) - len(c["reports"]))


_CHECK.update(D07=_reconcile, D08=_mirrors)


def _issuance(c, exact=False):
    balance = defaultdict(lambda: dict.fromkeys(c["accounts"], 20))
    touched = set()
    outflow = inflow = 0
    for t, a, q in c["events"]:
        balance[t][a] += q
        assert balance[t][a] >= 0
        if t == c["target"]:
            touched.add(a)
            if q < 0:
                outflow -= q
            else:
                inflow += q
    final = balance[c["target"]]
    change = sum(final.values()) - 80
    assert change == inflow - outflow
    unchanged = sum(k in touched and final[k] == 20 for k in c["accounts"])
    action = "custody" if unchanged else "transfer"
    if change:
        action = "burn" if change < 0 else "mint"
    category = (
        "plus two or more"
        if change >= 2
        else "plus one"
        if change == 1
        else "zero"
        if not change
        else "negative"
    )
    return dict(
        credit=inflow,
        debit=outflow,
        supply=change if exact else category,
        flat=_bucket(unchanged, exact),
        result=action,
        topic=len(balance) - 1,
    )


def _receipt(c, exact=False):
    amounts = [q for v, a, q in c["rows"] if v == c["vault"] and a == c["actor"]]
    principal = sum(amounts)
    rewards = [sum(amounts[:i]) * c["rate_pct"] // 100 for i in range(1, len(amounts) + 1)]
    total = sum(rewards)
    pre = c["opening"] - principal
    candidates = {
        "lock": (pre - principal, 2 * principal, total),
        "claim": (pre + total, principal, 0),
        "release": (pre + principal, 0, total),
        "revoke": (pre + principal + total, 0, 0),
    }
    for cash, locked, owed in candidates.values():
        assert min(cash, locked, owed) >= 0
        assert cash + locked + owed == c["opening"] + total
    (answer,) = [k for k, (cash, locked, owed) in candidates.items() if cash == c["closing"]]
    out = {"yield" + str(i): _bucket(q, exact) for i, q in enumerate(rewards, 1)}
    change = c["closing"] - pre
    out["effect"] = (
        change
        if exact
        else (
            "negative" if change < 0 else "1-5" if change <= 5 else "6-9" if change <= 9 else "10 or more"
        )
    )
    return dict(out, principal=principal, result=answer, topic=len(c["rows"]) - len(amounts))


_CHECK.update(D09=_issuance, D10=_receipt)
