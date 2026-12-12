"""Synthetic accounting experiments adapted from the audited local design sessions."""
from copy import deepcopy
from common import node


info = {
    'C01': dict(
        name='Fee routing with aggregation and rounding burns', source='C01.json', status='repaired',
        review='Qwen mixed integer and string IDs, spent a shrinking base, counted the residue as both held and burned, and asserted a false argmax prerequisite. Retain the proposed fee DAG, integer edge floors and sink attribution. Use one gross base per sender, explicit terminal sinks, bounded small transfers, and actual inflows for the questions.',
        validation='Reverse recursive gross receipts with a rational edge calculation. Reconcile all senders, terminal credits and burns. Check order invariance.',
        difficulty='Two or three paths, then a second merge and split. Extra unrelated fee lines.'),
    'C02': dict(
        name='Epoch rewards with decaying vesting tranches', source='C01.json', status='repaired',
        review='Qwen divided a prematurely truncated decay factor by 100, changed the schedule near the horizon, and linked unrelated validators cyclically. Preserve rates, immediate halves and two delayed releases. Fix integer timing, expose unpaid liabilities and ask how many bills the paid total covers. Restrict gross amounts to four possible values per epoch.',
        validation='Forward payment calendar with separate loss and outstanding liability accounts. Check gross issuance against all three.',
        difficulty='Two through four epochs with varying rates and overlapping tranches. Extra validators.'),
}

_RULES = {
    'C01': (
        'Each fee line [payer, recipient, bps] forwards floor(gross received by payer * bps / 10000) '
        'integer units. The listed source starts with the fee. Others start at zero. Lines form a DAG. '
        'Combine all incoming amounts before splitting, regardless of line order. All outgoing lines of a payer '
        'use the same gross base. Burn each payer’s residual once. An account with no outgoing lines keeps its receipts.'),
    'C02': (
        'Rows are successive epochs starting at 1. Each validator earns floor(stake * rate_bps / 10000) new units in each row. '
        'Pay floor(earned / 2) immediately. Of the remainder, schedule floor(remainder / 2) one epoch later and '
        'the rest two epochs later. A tranche of x scheduled d epochs later pays floor(x * (9/10)^d) then, burning '
        'the difference. Keep later tranches pending. No reinvestment or spending before the end of the final row. '
        'At that snapshot validator A uses paid rewards alone to buy up to three equal vouchers at the listed unit price.'),
}


def _fee(rng, level, noise):
    # Fee 10..13 and at most 3000 bps make the incoming amounts fit 0..3.
    lines = [['V0', k, rng.randint(1600, 3000)] for k in ('V1', 'V2')]
    if level >= 2:
        lines.append(['V0', 'V3', rng.randint(1600, 3000)])
    # Up to three final credits of size 1 or a pair of credits of size 2 and 1.
    for _, k, _ in list(lines):
        dst = 'V4' if level == 3 and k != 'V3' else 'Z'
        ceiling = 9500 if level == 1 and k == 'V1' else 6400
        lines.append([k, dst, rng.choice([rng.randint(2600, ceiling), ceiling])])
    if level == 3:
        lines.append(['V4', 'Z', rng.choice([5500, 8100, 10000, 10000])])
    # An always-present unrelated branch, sharing the gross source.
    lines.append(['V0', 'R', rng.randint(1, 300)])
    for i in range(noise):
        lines.append(['V0', 'N' + str(i), rng.randint(1, 300)])
    rng.shuffle(lines)
    return dict(source='V0', fee=rng.randint(10, 13), lines=lines)


def _fee_steps(case):
    received = {case['source']: case['fee']}
    parents = {}
    steps = []
    # Process senders by the explicitly constructed topological ID order.
    for src, dst, bps in sorted(case['lines']):
        amount = received[src] * bps // 10000
        received[dst] = received.get(dst, 0) + amount
        if dst == 'R' or dst.startswith('N'):
            continue
        k = 'pay' + src + dst
        steps.append(node(k, f'How many units does {src} forward to {dst}?', range(4),
                          amount, parents.get(src, [])))
        parents.setdefault(dst, []).append(k)
    steps.append(node('result', 'How many fee units does Z keep?', range(4),
                      received['Z'], parents['Z']))
    steps.append(node('topic', 'How many lines send to R or to IDs beginning with N?',
                      [0, 1, 2, 3], sum(b == 'R' or b.startswith('N') for a, b, p in case['lines'])))
    return steps


_GROSS = (2, 8, 14, 20)
_PAID = ((1, 4, 7, 10), (1, 5, 9, 14), (1, 6, 12, 18))


def _reward(rng, level, noise):
    rows = []
    for _ in range(1 + level):
        rate = rng.choice([25, 50, 100, 125, 200])
        stakes = {v: (rng.choice(_GROSS) * 10000 + rng.randrange(10000)) // rate
                  for v in 'ABCD'[:2+noise]}
        rows.append(dict(rate_bps=rate, stakes=stakes))
    return dict(epochs=rows, price=4 * level + 2)


def _reward_steps(case):
    rows = case['epochs']
    steps, paid = [], []
    for e, row in enumerate(rows, 1):
        gross = row['stakes']['A'] * row['rate_bps'] // 10000
        immediate = gross // 2
        locked = gross - immediate
        d = min(2, len(rows) - e)
        released = [x * 9**i // 10**i for i, x in enumerate((locked // 2, locked - locked // 2), 1) if i <= d]
        paid.append(immediate + sum(released))
        steps.extend([
            node('gross'+str(e), f'How much does A earn before vesting in epoch {e}?', _GROSS, gross),
            node('paid'+str(e), f'How much of A’s epoch {e} award has been paid by the snapshot?',
                 _PAID[d], paid[-1], ['gross'+str(e)]),
        ])
    steps.append(node('result', 'What is the maximum number of vouchers A can buy at the snapshot?',
                      range(4), min(3, sum(paid) // case['price']), ['paid'+str(e) for e in range(1, len(rows)+1)]))
    steps.append(node('topic', 'How much does B earn before vesting in epoch 1?', _GROSS,
                      rows[0]['stakes']['B'] * rows[0]['rate_bps'] // 10000))
    return steps


_MAKE = {'C01': _fee, 'C02': _reward}
_SOLVE = {'C01': _fee_steps, 'C02': _reward_steps}
_PARAPHRASE = {
    'C01': 'After the fee distribution, what is the final balance of Z?',
    'C02': 'At the final epoch end, how many of the three vouchers can A afford with payments received?',
}


def make(g, rng, level, noise):
    return _MAKE[g](rng, level, noise)


def rules(g):
    return _RULES[g]


def solve(g, case):
    return _SOLVE[g](case)


def paraphrase(g, case):
    return _PARAPHRASE[g]


def _alternatives(g, c):
    if g == 'C01':
        yield c, 'fee', range(10, 14)
        for line in c['lines']:
            if line[1] in ('V1', 'V2', 'V3'):
                yield line, 2, (1300, 3000)
            elif line[0] in ('V1', 'V2', 'V3'):
                max_rate = 9500 if line[0] == 'V1' and not any(l[1] == 'V3' for l in c['lines']) else 6400
                yield line, 2, (2600, max_rate)
    elif g == 'C02':
        for row in c['epochs']:
            yield row['stakes'], 'A', [x * 10000 // row['rate_bps'] for x in _GROSS]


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
