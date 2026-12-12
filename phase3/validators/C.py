"""Cross-check synthetic accounting keys from the public case only."""

from collections import defaultdict
from fractions import Fraction
from functools import cache


def _fee(c):
    lines = c["lines"]
    source = c["source"]
    assert source not in [v for _, v, _ in lines]
    assert len({(u, v) for u, v, _ in lines}) == len(lines)
    accounts = {a for u, v, _ in lines for a in (u, v)}

    @cache
    def balance(v):
        if v == source:
            return c["fee"]
        return sum(moved(u, p) for u, dest, p in lines if dest == v)

    def moved(u, p):
        assert 0 <= p <= 10000
        return int(Fraction(p, 10000) * balance(u))

    burns, terminal = 0, 0
    for u in accounts:
        shares = [p for a, v, p in lines if a == u]
        if shares:
            assert sum(shares) <= 10000
            residue = balance(u) - sum(moved(u, p) for p in shares)
            assert residue >= 0
            burns += residue
        else:
            terminal += balance(u)
    assert terminal + burns == c["fee"]
    transfers = {"pay" + a + b: moved(a, p) for a, b, p in lines if b in {"V1", "V2", "V3", "V4", "Z"}}
    return dict(transfers, result=balance("Z"), topic=len(accounts - {"V0", "V1", "V2", "V3", "V4", "Z"}))


def _reward(c):
    out = {}
    rows = c["epochs"]
    for validator in rows[0]["stakes"]:
        pending = defaultdict(list)
        paid = defaultdict(int)
        issued = burned = 0
        for i, row in enumerate(rows, 1):
            gross = int(Fraction(row["rate_bps"], 10000) * row["stakes"][validator])
            if validator == "A":
                out["gross" + str(i)] = gross
            if validator == "B" and i == 1:
                out["topic"] = gross
            issued += gross
            upfront, odd = divmod(gross, 2)
            paid[i] = upfront
            first, extra = divmod(upfront + odd, 2)
            pending[i + 1].append((i, first))
            pending[i + 2].append((i, first + extra))
            for grant, face in pending.pop(i, []):
                cash = int(face * Fraction(9, 10) ** (i - grant))
                paid[grant] += cash
                burned += face - cash
            unpaid = sum(face for due in pending.values() for _, face in due)
            assert sum(paid.values()) + burned + unpaid == issued
        if validator == "A":
            out.update({"paid" + str(n): v for n, v in paid.items()})
            out["result"] = max(k for k in range(4) if k * c["price"] <= sum(paid.values()))
    return out


_CHECK = {"C01": _fee, "C02": _reward}


def check(g, case):
    return _CHECK[g](case)


def _pool(c, exact=False):
    out, totals = {}, {}
    i = 0
    for p, rate, d, b in c["cycles"]:
        if p not in totals:
            totals[p] = [c["opening_deposit_each"], c["opening_deposit_each"], 0, 0]
        bal = totals[p]

        def position():
            return bal[0] - bal[2], bal[1] - bal[3]

        a, s = position()
        award = int(Fraction(rate, 10000) * a)
        px = Fraction(a, s + award)
        minted = max(1, int(d / px))
        bal[0] += d
        bal[1] += award + minted
        a, s = position()
        assert s >= b and s >= a
        value = Fraction(a, s) * b
        payment = int(value)
        assert payment <= value < payment + 1
        bal[2] += payment
        bal[3] += b
        assert min(position()) > 0
        if p == c["target"]:
            i += 1
            bucket = (
                "0" if not award else "1-5" if award <= 5 else "6-15" if award <= 15 else "16 or more"
            )
            out["award" + str(i)] = award if exact else bucket
            out["mint" + str(i)] = minted if exact or minted < 4 else "4 or more"
            out["payout" + str(i)] = payment
    assets, shares, redeemed, burned = totals[c["target"]]
    assert shares - burned >= 3
    result = max(i for i in range(4) if i * (shares - burned) <= 3 * (assets - redeemed))
    return dict(out, result=result, topic=sum(p != c["target"] for p, *_ in c["cycles"]))


def _normalized(c):
    assert len(set(c["priority"])) == 4
    values = {}
    origins = {}
    out = {}
    for t, origin, raw, path in c["postings"]:
        if t not in c["priority"]:
            continue
        assert t not in values
        v = raw
        for i, (n, d, m) in enumerate(path, 1):
            q = Fraction(n * v, d)
            if m == "F":
                v = int(q)
            elif m == "E":
                v = round(q)
            else:
                assert m == "H"
                v = int(q + Fraction(1, 2))
            out[f"conversion{1 + c['priority'].index(t)}x{i}"] = v
        origins[t] = origin
        values[t] = v
    winner = min(values, key=lambda t: (-values[t], c["priority"].index(t)))
    assert sum(values.values()) == sum(values[k] for k in c["priority"])
    return dict(
        out, winner=1 + c["priority"].index(winner), result=origins[winner], topic=len(c["postings"]) - 4
    )


_CHECK.update(C03=_pool, C04=_normalized)
_EXACT = {"C03": _pool}


def check_values(g, case, trace):
    if g in _EXACT:
        expected = _EXACT[g](case, exact=True)
        assert {n["key"]: str(n["value"]) for n in trace} == {k: str(v) for k, v in expected.items()}


def _lots(c):
    from collections import Counter
    from itertools import product

    tagged, regular = [], []
    for asset, owner, n, beneficiary in c["lots"]:
        if asset == "ALPHA":
            if beneficiary is None:
                regular.extend([owner] * n)
            else:
                tagged.extend([beneficiary] * n)
    target = c["target"]
    fifo = (tagged + regular)[:3]
    need = 3 - len(tagged[:3])
    caps = Counter(regular)
    quota = [Fraction(caps[k] * need, len(regular)) for k in "ABCD"]
    candidates = [
        v
        for v in product(range(need + 1), repeat=4)
        if sum(v) == need and all(n <= caps[k] for k, n in zip("ABCD", v))
    ]
    alloc = min(
        candidates, key=lambda v: (sum((n - q) ** 2 for n, q in zip(v, quota)), tuple(-n for n in v))
    )
    pooled = tagged[:3] + [k for k, n in zip("ABCD", alloc) for _ in range(n)]
    for stream in [pooled, fifo]:
        assert len(stream) == 3 and Counter(stream) <= Counter(regular + tagged)
    a, b = fifo.count(target), pooled.count(target)
    result = (
        "neither"
        if a + b == 0
        else "same positive"
        if a == b
        else "more FIFO"
        if a > b
        else "more pooled"
    )
    return dict(
        free=need,
        tag=tagged[:3].count(target),
        pool=b,
        fifo=a,
        result=result,
        topic=sum(asset == "BETA" for asset, *_ in c["lots"]),
    )


def _decay(c, exact=False):
    scores = dict.fromkeys("ABCD", 0)
    for start in range(c["T"] - c["W"] + 1, c["T"]):
        for k, s, n in c["deposits"]:
            if start <= s < c["T"]:
                scores[k] += n
    total = sum(scores.values())
    amounts = {k: Fraction(v, total) for k, v in scores.items()}
    assert sum(amounts.values()) == 1
    winner = min(amounts, key=lambda k: (-amounts[k], k))
    out = {}
    for k, n in scores.items():
        out["score" + k] = (
            n if exact else "10 or more" if n > 9 else "6-9" if n > 5 else "3-5" if n > 2 else "0-2"
        )
    return dict(
        out, result=winner, topic=len(c["deposits"]) - sum(s < c["T"] for k, s, n in c["deposits"])
    )


_CHECK.update(C05=_lots, C06=_decay)
_EXACT["C06"] = _decay


def _pending(c, exact=False):
    gaps = dict.fromkeys("ABCD", 0)
    groups = defaultdict(list)
    for i, (u, v, q, t, r) in enumerate(c["transfers"]):
        if t > c["E"]:
            gaps[u] -= q
            gaps[v] += q
            groups[u].append((-q, i, r))
            groups[v].append((-q, i, r))
    assert sum(gaps.values()) == 0
    winner = min(groups, key=lambda k: (-abs(gaps[k]), k))
    minus_amount, idx, role = min(groups[winner])
    out = {}
    for k, d in gaps.items():
        x = abs(d)
        out["gap" + k] = (
            x if exact else "6 or more" if x >= 6 else "3-5" if x >= 3 else "1-2" if x else "0"
        )
    return dict(out, account=winner, amount=-minus_amount, result=role, topic=c["transfers"][0][0])


def _fork(c, exact=False):
    children = defaultdict(list)
    for k, p, w, legs in c["blocks"]:
        children[p].append((k, w, legs))
    noise = sum(t == "Y" for t, v in c["transactions"].values())
    todo = [("root", 0, dict(X=6, Y=6), dict(X=6, Y=6), set())]
    tips = {}
    seen = set()
    while todo:
        k, total, a, b, included = todo.pop()
        assert k not in seen
        seen.add(k)
        if not children[k]:
            tips[k] = (total, a["X"])
        for child, w, legs in children[k]:
            left, right = a.copy(), b.copy()
            done = included.copy()
            for tx in legs:
                if tx in done:
                    continue
                done.add(tx)
                asset, n = c["transactions"][tx]
                left[asset] += n
                right[asset] -= n
                assert min(left[asset], right[asset]) >= 0 and left[asset] + right[asset] == 12
            todo.append((child, total + w, left, right, done))
    assert set(c["tips"]) == set(tips) and len(seen) == len(c["blocks"]) + 1
    out = {}
    for i, t in enumerate(c["tips"], 1):
        w = tips[t][0]
        out["work" + str(i)] = (
            w if exact else "1-3" if w <= 3 else "4-6" if w <= 6 else "7-9" if w <= 9 else "10 or more"
        )
    t = min(tips, key=lambda k: (-tips[k][0], c["tips"].index(k)))
    return dict(out, tip=1 + c["tips"].index(t), result=tips[t][1], topic=noise)


_CHECK.update(C07=_pending, C08=_fork)
_EXACT.update(C07=_pending, C08=_fork)


def _mint(c):
    books = defaultdict(lambda: [5000, [0] * 4, 0])
    out = {}
    other = i = 0
    for asset, mint, w in c["epochs"]:
        gross, payments, last = books[asset]
        gross += mint
        available = gross - 5000 - sum(payments)
        assert available == mint + last
        for k, v in enumerate(w):
            q = max(n for n in range(available + 1) if n * sum(w) <= v * available)
            payments[k] += q
        pending = gross - 5000 - sum(payments)
        assert 0 <= pending < 4
        books[asset] = [gross, payments, pending]
        if asset == c["target"]:
            i += 1
            out["remainder" + str(i)] = pending
        else:
            other += 1
    gross, payments, burn = books[c["target"]]
    assert 5000 + sum(payments) == gross - burn
    return dict(out, result=5000 + sum(payments), topic=other)


def _rent(c, exact=False):
    opening = dict(zip("ABCD", c["opening_slots"]))
    rows = [(r, m) for t, r, m in c["periods"] if t == c["target"]]
    treasury = 0
    balances = dict.fromkeys("ABCD", 1000)
    out = {}
    for i, (rates, _) in enumerate(rows):
        holdings = {
            k: n + sum((dst == k) - (src == k) for _, (src, dst) in rows[:i]) for k, n in opening.items()
        }
        assert sum(holdings.values()) == sum(opening.values()) and min(holdings.values()) > 0
        charges = {k: r * holdings[k] for k, r in zip("ABCD", rates)}
        collected = sum(charges.values())
        out["pool" + str(i + 1)] = (
            collected
            if exact
            else (
                "below 50"
                if collected < 50
                else "50-69"
                if collected < 70
                else "70-89"
                if collected < 90
                else "90 or more"
            )
        )
        treasury += collected
        for k in "ABCD":
            returned = int(Fraction(holdings[k], sum(opening.values())) * collected)
            balances[k] += returned - charges[k]
            treasury -= returned
        assert treasury >= 0 and sum(balances.values()) + treasury == 4000 and min(balances.values()) >= 0
    for k, b in balances.items():
        out["cost" + k] = (
            1000 - b
            if exact
            else "negative"
            if b > 1000
            else "zero"
            if b == 1000
            else "1-10"
            if b >= 990
            else "11 or more"
        )
    return dict(
        out, result=min(balances, key=lambda k: (balances[k], k)), topic=len(c["periods"]) - len(rows)
    )


_CHECK.update(C09=_mint, C10=_rent)
_EXACT["C10"] = _rent
