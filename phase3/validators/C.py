"""Cross-check synthetic accounting keys from the public case only."""
from collections import defaultdict
from fractions import Fraction
from functools import cache


def _fee(c):
    lines = c['lines']
    source = c['source']
    assert source not in [v for _, v, _ in lines]
    assert len({(u, v) for u, v, _ in lines}) == len(lines)
    accounts = {a for u, v, _ in lines for a in (u, v)}

    @cache
    def balance(v):
        if v == source:
            return c['fee']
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
    assert terminal + burns == c['fee']
    transfers = {'pay'+a+b: moved(a, p) for a, b, p in lines if b in {'V1','V2','V3','V4','Z'}}
    return dict(transfers, result=balance('Z'), topic=len(accounts - {'V0','V1','V2','V3','V4','Z'}))


def _reward(c):
    out = {}
    rows = c['epochs']
    for validator in rows[0]['stakes']:
        pending = defaultdict(list)
        paid = defaultdict(int)
        issued = burned = 0
        for i, row in enumerate(rows, 1):
            gross = int(Fraction(row['rate_bps'], 10000) * row['stakes'][validator])
            if validator == 'A':
                out['gross'+str(i)] = gross
            if validator == 'B' and i == 1:
                out['topic'] = gross
            issued += gross
            upfront, odd = divmod(gross, 2)
            paid[i] = upfront
            first, extra = divmod(upfront + odd, 2)
            pending[i+1].append((i, first))
            pending[i+2].append((i, first+extra))
            for grant, face in pending.pop(i, []):
                cash = int(face * Fraction(9, 10)**(i-grant))
                paid[grant] += cash
                burned += face - cash
            unpaid = sum(face for due in pending.values() for _, face in due)
            assert sum(paid.values()) + burned + unpaid == issued
        if validator == 'A':
            out.update({'paid'+str(n): v for n, v in paid.items()})
            out['result'] = max(k for k in range(4) if k * c['price'] <= sum(paid.values()))
    return out


_CHECK = {'C01': _fee, 'C02': _reward}


def check(g, case):
    return _CHECK[g](case)
