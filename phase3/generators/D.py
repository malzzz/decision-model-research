"""Synthetic execution semantics. IDs have no meaning beyond equality."""
from collections import Counter
from copy import deepcopy
from common import node


info = {
    'D01': dict(
        name='Net participant shape with a fee collector', source='D01.json', status='repaired',
        review='Qwen compared conserved totals, making non-fee distributions and collections unreachable. It also sampled three peers from two. Keep transfer leaves and the sink. Compare counts by sign after netting, let the sink take precedence, and vary depth within each economic class.',
        validation='Per-account incoming and outgoing partitions, all-token conservation and an explicit truth table. Apply a bijection to all IDs.',
        difficulty='Nested frames and additional offsetting legs on the main token. Unrelated token transfers.'),
    'D02': dict(
        name='Missing reserve movement from partial event logs', source='D01.json', status='repaired',
        review='Qwen sampled signed postings independently while requiring zero sum, added different assets together and proposed an invalid counterfactual. Retain the reserve invariant and economic labels. Omit only reserve postings, reconstruct each from outsiders, specify exact sign semantics, and keep the number of rows independent of the action.',
        validation='Recover the reserve account via per-token double-entry accounting, validate exclusive sign patterns and independently permute identifiers.',
        difficulty='Longer outsider journals including offsetting signed movements. Unrelated third-asset entries.'),
}

_RULES = {
    'D01': (
        'Each successful call frame has a path and leaves [sender, receiver, token, units]. Count every leaf once, '
        'including nested frames. Net only the focus token, credit minus debit. A positive net at the collector means '
        'fee-bearing, overriding all other classes. Otherwise compare participant counts, excluding the collector. '
        'More net gainers than net payers means distribution, fewer means collection, and equal counts mean rebalance. '
        'Participants with zero net are neither gainers nor payers.'),
    'D02': (
        'In this transaction the log lists all balance changes except those at one reserve. Each row gives '
        '[account, token, signed units]. Positive credits, negative debits. All tokens are conserved individually. '
        'Infer reserve changes for both listed pool assets only. A gain in at least one with no loss means deposit, '
        'a loss with no gain means withdrawal, opposite movements mean swap, and zero changes in both mean transfer '
        'among outsiders. Other tokens are outside this pool.'),
}

_FLOW = ('distribution', 'collection', 'rebalance', 'fee-bearing')
_NET = ('loss', 'flat', 'gain of one', 'gain of at least two')
_SIGNS = ('more gainers', 'more payers', 'equal positive counts', 'both counts zero')
_EVENTS = ('deposit', 'withdrawal', 'swap', 'transfer')


def _ids(rng):
    return ['0x%04x' % i for i in rng.sample(range(65536), 8)]


def _flow(rng, level, noise):
    a, b, c, sink, focus, other, _, _ = _ids(rng)
    legs = []
    for peer in [b, c]:
        legs.extend([[a, peer, focus, rng.randint(1, 6)], [peer, a, focus, rng.randint(1, 6)]])
    base = rng.randint(1, 6)
    fee = rng.choice([0, 0, 0, rng.randint(1, 3)])
    legs.extend([[a, sink, focus, base+fee], [sink, a, focus, base]])
    for _ in range(level-1):
        u, v = rng.sample([a, b, c], 2)
        legs.extend([[u, v, focus, rng.randint(1, 5)], [v, u, focus, rng.randint(1, 5)]])
    for _ in range(noise):
        u, v = rng.sample([a, b, c, sink], 2)
        legs.append([u, v, other, rng.randint(1, 6)])
    rng.shuffle(legs)
    frames = [dict(path=[0]*(i+1), leaves=legs[i::level]) for i in range(level)]
    return dict(participants=rng.sample([a, b, c], 3), collector=sink, focus=focus, frames=frames)


def _flow_steps(c):
    delta = Counter()
    for frame in c['frames']:
        for src, dst, t, n in frame['leaves']:
            if t == c['focus']:
                delta[src] -= n
                delta[dst] += n
    steps = []
    for i, who in enumerate(c['participants'], 1):
        v = delta[who]
        steps.append(node('net'+str(i), f'What is the focus-token net category of participant {i} in listed order?',
                          _NET, _NET[max(0, min(3, v+1))], value=v))
    counts = [n['answer'] for n in steps]
    gains = counts.count(_NET[2]) + counts.count(_NET[3])
    losses = counts.count(_NET[0])
    shape = 0 if gains > losses else 1 if losses > gains else 2 if gains else 3
    steps.append(node('counts', 'How do participant counts compare after netting the focus token?',
                      _SIGNS, _SIGNS[shape], ['net1','net2','net3']))
    fee = delta[c['collector']]
    steps.append(node('sink', 'What is the collector’s net gain in focus-token units?', range(4), fee))
    steps.append(node('result', 'Which economic class describes the focus-token flows?',
                      _FLOW, _FLOW[3 if fee else min(2, shape)], ['counts','sink']))
    steps.append(node('topic', 'Who sent the first listed leaf of the first frame?',
                      ['participant 1', 'participant 2', 'participant 3', 'collector'],
                      ['participant 1', 'participant 2', 'participant 3', 'collector'][
                          (c['participants']+[c['collector']]).index(c['frames'][0]['leaves'][0][0])]))
    return steps


def _events(rng, level, noise):
    a, b, x, y, z, r, _, _ = _ids(rng)
    rows = []
    for tok in [x, y]:
        gross = rng.randint(2, 8)
        change = rng.choice([-1, -1, 0, 0, 0, 0, 1, 2])
        u, v = rng.sample([a, b], 2)
        rows.extend([[u, tok, gross], [v, tok, -gross-change]])
        for _ in range(level-1):
            n = rng.randint(1, 8)
            u, v = rng.sample([a, b], 2)
            rows.extend([[u, tok, n], [v, tok, -n]])
    for _ in range(noise):
        rows.append([rng.choice([a, b]), z, rng.choice([-2, -1, 1, 2])])
    rng.shuffle(rows)
    return dict(reserve=r, pool_assets=[x, y], log=rows)


def _event_steps(c):
    steps = []
    flags = set()
    for i, t in enumerate(c['pool_assets'], 1):
        net = -sum(q for a, token, q in c['log'] if token == t)
        steps.append(node('reserve'+str(i), f'What is the signed reserve change for pool asset {i} in listed order?',
                          [-1, 0, 1, 2], net))
        if net:
            flags.add(net > 0)
    action = _EVENTS[2] if len(flags)==2 else _EVENTS[0] if True in flags else _EVENTS[1] if flags else _EVENTS[3]
    steps.append(node('result', 'Which economic operation does the pool record?', _EVENTS, action,
                      ['reserve1','reserve2']))
    signs = ['credit, credit','credit, debit','debit, credit','debit, debit']
    a, b = c['log'][:2]
    steps.append(node('topic', 'What are the directions of the first two listed outsider entries, in order?',
                      signs, signs[2*(a[2]<0) + (b[2]<0)]))
    return steps


_MAKE = {'D01': _flow, 'D02': _events}
_SOLVE = {'D01': _flow_steps, 'D02': _event_steps}
_PARAPHRASE = {
    'D01': 'After applying the collector rule, how should the focus-token movement be classified?',
    'D02': 'Which transaction type follows from the inferred changes in the two pool assets?',
}


def make(g, rng, level, noise):
    return _MAKE[g](rng, level, noise)


def rules(g):
    return _RULES[g]


def solve(g, case):
    return _SOLVE[g](case)


def paraphrase(g, case):
    return _PARAPHRASE[g]


def rename(g, case):
    def relabel(v):
        if isinstance(v, dict):
            return {relabel(k): relabel(val) for k, val in v.items()}
        if isinstance(v, list):
            return [relabel(item) for item in v]
        if isinstance(v, str) and v.startswith('0x'):
            return '0x%04x' % (int(v[2:], 16) ^ 0xffff)
        return v
    return relabel(case)


def _alternatives(g, c):
    if g == 'D01':
        rows = [row for frame in c['frames'] for row in frame['leaves'] if row[2] == c['focus']]
        incoming = next(l for l in rows if l[1] == c['collector'])
        refund = next(l for l in rows if l[0] == c['collector'])
        yield incoming, 3, [refund[3], refund[3]+1]
    elif g == 'D02':
        for t in c['pool_assets']:
            current = -sum(row[2] for row in c['log'] if row[1] == t)
            for row in c['log']:
                if row[1] == t:
                    yield row, 2, [row[2] + current - new for new in (-1,0,1,2) if row[2] + current - new]


def mutate(g, case):
    c = deepcopy(case)
    def answer():
        return next(n['answer'] for n in solve(g, c) if n['key'] == 'result')
    previous = answer()
    for obj, key, choices in _alternatives(g, c):
        old = obj[key]
        for x in choices:
            obj[key] = x
            if answer() != previous:
                return c
        obj[key] = old
    return None
