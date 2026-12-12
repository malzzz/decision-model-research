"""Independent computations from visible inputs only."""
import functools


@functools.lru_cache(maxsize=4096)
def _reduce(word):
    # Explore ALL deletion orders on small blocks and check confluence.
    reductions = {_reduce(word[:i] + word[i+2:])
                  for i, (a, b) in enumerate(zip(word, word[1:]))
                  if a[1] == b[1] and a[0] != b[0]}
    if not reductions:
        return word
    assert len(reductions) == 1
    return next(iter(reductions))


def _word(data):
    inverse_table = {'+A': [3, 0, 1, 2], '-A': [1, 2, 3, 0],
                     '+B': [1, 3, 0, 2], '-B': [2, 0, 3, 1]}
    out = {}
    chain = []
    for i, block in enumerate(data['blocks'], 1):
        symbols = tuple(s for s in block if not s.startswith('~'))
        assert len(symbols) % 2 and set(symbols) <= inverse_table.keys()
        sym = out[f's{i}'] = _reduce(symbols)[0]
        chain.append(inverse_table[sym])
        images = []
        for dest in range(4):
            y = dest
            for preimage in reversed(chain):
                y = preimage[y]
            if y == data['start']:
                images.append(dest)
        (out[f'x{i}'],) = images
    out['result'] = out.pop(f'x{len(chain)}')
    out['topic'] = ''.join(map(''.join, data['blocks'])).count('A') % 4
    return out


def _grid(data):
    out = {}
    active = ''.join(x for x in data['path'] if len(x) == 1)
    legs = active.split('S')
    for i in range(1, len(legs)+1):
        def coord(axis):
            shift = 0
            for leg in reversed(legs[:i]):
                plus, minus = ['DU', 'RL'][axis]
                shift += leg.count(plus) - leg.count(minus)
                axis ^= 1
            return (data['start'][1-axis] + shift) % 4
        out[f'r{i}'] = coord(0)
        out[f'c{i}'] = coord(1)
    out['result'] = ('bottom' if out[f'r{i}'] >= 2 else 'top') + (
        ' right' if out[f'c{i}'] >= 2 else ' left')
    out['topic'] = ''.join(data['path']).count('R') % 4
    return out


def check(g, case):
    return {'A01': _word, 'A02': _grid}[g](case)
