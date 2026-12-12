"""Associative and compositional tasks. Review and lineage for each design below."""
from copy import deepcopy
from common import node

info = {
    'A01': dict(name='Reduced word selectors', source='A01.json', status='repaired',
        review='Qwen4 proposed stack cancellation followed by permutation composition. '
        'Doubling has no inverse at m=4 or 6, the trace reset every step and the proposed anchor '
        'was a constant rule. Use two invertible cycles on four points. Apply only the first '
        'survivor of each odd block so reduction matters. Ask for actual survivors and images.',
        validation='Recursive innermost pair removal plus inverse-image search over four possible outputs.',
        difficulty='Number and length of odd blocks, inactive insertions.'),
    'A02': dict(name='Toroidal coordinates', source='A01.json', status='repaired',
        review='Keep Qwen4 movement and swap operator, distractors and wrap semantics. '
        'Grid sizes 3 and 4 exceeded four possible endpoints and the S-definition question '
        'was constant. Use row and column checkpoints joined by a final quadrant query on 4 by 4. '
        'Make swaps mandatory and drop identity-only segments.',
        validation='Reverse coordinate ancestry, count net displacement on each axis through swaps.',
        difficulty='Number of turns and translations on both axes, ignored operations and cells.')
}

SIGNS = ('+A', '-A', '+B', '-B')
QUADS = ('top left', 'top right', 'bottom left', 'bottom right')


def _insert_noise(rng, rows, noise, options):
    for _ in range(noise * 2):
        row = rng.choice(rows)
        row.insert(rng.randrange(len(row) + 1), '~' + rng.choice(options))


def make(g, rng, level, noise):
    if g == 'A01':
        blocks = []
        for _ in range(level + 1):
            symbols = [rng.choice(SIGNS) for _ in range(level * 2 - 1)]
            i = rng.randrange(len(symbols) + 1)
            x = rng.choice(SIGNS)
            blocks.append(symbols[:i] + [x, _inverse(x)] + symbols[i:])
        start = rng.randrange(4)
        _insert_noise(rng, blocks, noise, SIGNS)
        return dict(start=start, blocks=blocks)
    if g == 'A02':
        start = [rng.randrange(4), rng.randrange(4)]
        rows = []
        for _ in range(level + 1):
            row = [rng.choice('RL'), rng.choice('UD')] + rng.choices('RLDU', k=level)
            rng.shuffle(row)
            rows.append(row)
        _insert_noise(rng, rows, noise, 'RLDUS')
        path = rows[0].copy()
        for row in rows[1:]:
            path.extend(['S', *row])
        return dict(start=start, path=path,
                    extra_cells=[[rng.randrange(4), rng.randrange(4)] for _ in range(noise)])
    raise KeyError(g)


def _inverse(x):
    return ('-' if x[0] == '+' else '+') + x[1]


def rules(g):
    return {
        'A01': 'Ignore symbols prefixed by ~. In each block separately, repeatedly remove adjacent '
        'opposite signs of the same letter (either order) until no more cancel. Each block has an odd '
        'active length. Starting at start, apply ONLY the first surviving symbol of each block, in '
        'block order. +A advances one place around cycle (0,1,2,3), +B around (0,2,3,1). '
        'A minus sign moves one place backwards in that cycle. Number blocks from 1.',
        'A02': 'On a 4 by 4 grid, begin at start=[row,column], both numbered 0 to 3. Follow path '
        'in order. Ignore extra_cells and operations prefixed by ~. R increases column by one, L '
        'decreases it by one, D increases row by one, U decreases it by one. Both coordinates wrap '
        'modulo 4. S exchanges row and column. A leg consists of the moves between active swaps '
        '(include the initial and final stretches). Number legs from 1 and measure their endpoints '
        'before any following swap. Rows 0 and 1 are top, 2 and 3 bottom. Columns 0 and 1 are left, '
        '2 and 3 right.'
    }[g]


def _word(case):
    x = case['start']
    out = []
    prior = []
    for i, block in enumerate(case['blocks'], 1):
        stack = []
        for sym in block:
            if sym.startswith('~'):
                continue
            if stack and stack[-1] == _inverse(sym):
                stack.pop()
            else:
                stack.append(sym)
        s = stack[0]
        out.append(node(f's{i}', f'Which symbol survives first from the left in fully reduced block {i}?',
                        SIGNS, s, value=stack))
        cycle = [0, 1, 2, 3] if s[1] == 'A' else [0, 2, 3, 1]
        x = cycle[(cycle.index(x) + (1 if s[0] == '+' else -1)) % 4]
        done = i == len(case['blocks'])
        key = 'result' if done else f'x{i}'
        q = 'Which point is reached after all blocks?' if done else f'Which point is reached after block {i}?'
        out.append(node(key, q, range(4), x, [*prior, f's{i}']))
        prior = [key]
    count = sum(s.endswith('A') for b in case['blocks'] for s in b)
    return [*out, node('topic', 'How many A symbols occur before cancellation, including inactive ones, modulo 4?',
                       range(4), count % 4)]


def _grid(case):
    r, c = case['start']
    out = []
    leg = 1
    pr, pc = [], []
    for op in case['path'] + ['end']:
        if op.startswith('~'):
            continue
        if op in ('S', 'end'):
            out.extend([
                node(f'r{leg}', f'What is the row at the end of leg {leg}?', range(4), r, pr),
                node(f'c{leg}', f'What is the column at the end of leg {leg}?', range(4), c, pc)])
            if op == 'end':
                break
            pr, pc = [f'c{leg}'], [f'r{leg}']
            r, c = c, r
            leg += 1
        elif op == 'R':
            c = (c + 1) % 4
        elif op == 'L':
            c = (c - 1) % 4
        elif op == 'D':
            r = (r + 1) % 4
        elif op == 'U':
            r = (r - 1) % 4
        else:
            raise ValueError(op)
    out.append(node('result', 'Which quadrant contains the endpoint of the full path?',
                    QUADS, QUADS[2 * (r // 2) + c // 2], [f'r{leg}', f'c{leg}']))
    out.append(node('topic', 'How many R operations are listed including inactive ones, modulo 4?',
                    range(4), sum(s.endswith('R') for s in case['path']) % 4))
    return out


def solve(g, case):
    return {'A01': _word, 'A02': _grid}[g](case)


def paraphrase(g, case):
    return {
        'A01': 'Where does the complete sequence of first surviving symbols send the starting point?',
        'A02': 'In which top/bottom and left/right region does the marker finish?'
    }[g]


def mutate(g, case):
    alt = deepcopy(case)
    if g == 'A01':
        alt['start'] = (alt['start'] + 1) % 4
    elif g == 'A02':
        alt['start'][0] = (alt['start'][0] + 2) % 4
    else:
        raise KeyError(g)
    return alt
