"""Alternative checks on the disclosed execution evidence only."""
from collections import defaultdict


def _flow(c):
    participants = c['participants']
    owners = participants + [c['collector']]
    assert len(set(owners)) == 4
    rows = [row for f in c['frames'] for row in f['leaves']]
    assert all(src in owners and dst in owners and src != dst and q > 0 for src,dst,t,q in rows)
    for asset in {t for _, _, t, _ in rows}:
        net = {u: sum(q for s,d,t,q in rows if d == u and t == asset)
                  - sum(q for s,d,t,q in rows if s == u and t == asset)
               for u in owners}
        assert not sum(net.values())
        if asset == c['focus']:
            focus = net
    q = [focus[u] for u in participants]
    fee = focus[c['collector']]
    assert 0 <= fee <= 3
    balance = sum((v > 0) - (v < 0) for v in q)
    counts = ('both counts zero' if not any(q) else 'equal positive counts' if not balance else
              'more payers' if balance < 0 else 'more gainers')
    if fee:
        action = 'fee-bearing'
    elif min(q) == 0 or 0 in q:
        action = 'rebalance'
    elif sorted(q)[1] > 0:
        action = 'distribution'
    else:
        action = 'collection'
    topic = 'collector' if rows[0][0] == c['collector'] else f'participant {participants.index(rows[0][0])+1}'
    return dict({'net'+str(i): 'loss' if x<0 else 'flat' if x==0 else
                 'gain of one' if x==1 else 'gain of at least two' for i,x in enumerate(q, 1)},
                sink=fee, counts=counts, result=action, topic=topic)


def _events(c):
    reserve = c['reserve']
    book = defaultdict(lambda: defaultdict(int))
    for u,t,d in c['log']:
        assert u != reserve and d
        book[t][u] += d
        book[t][reserve] -= d
    for balances in book.values():
        assert sum(balances.values()) == 0
    a, b = [book[t][reserve] for t in c['pool_assets']]
    truth = {'swap': a*b < 0, 'transfer': a == b == 0,
             'withdrawal': a+b < 0 and max(a,b) <= 0, 'deposit': a+b > 0 and min(a,b) >= 0}
    action, = [k for k,v in truth.items() if v]
    return dict(reserve1=a, reserve2=b, result=action,
                topic=', '.join('debit' if d < 0 else 'credit' for u,t,d in c['log'][:2]))


_CHECK = {'D01': _flow, 'D02': _events}


def check(g, case):
    return _CHECK[g](case)
