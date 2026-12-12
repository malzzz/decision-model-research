"""Temporal tasks derived from the local independent Qwen4 design sessions."""
from copy import deepcopy
from common import node

info = {
    'B01': dict(name='Conveyor buffers', source='B01.json', status='repaired',
        review="Qwen4 accessed event['station'] for advance events that lack it. Use uniform event "
        'tuples and the same FIFO, capacity, duplicate and invalid-station semantics. Ask about fronts '
        'at transfers instead of a variable-length buffer. A directed schedule makes earlier fronts '
        'real inputs to subsequent queues. Reject suffixes constant over all possible first transfers. '
        'Use per-transfer color shifts to distinguish transported colors. Overflow counts were not prerequisites.',
        validation='Station-wise immutable string reduction, including empty and full buffer cases.',
        difficulty='Length of the conveyor, batch capacity, local operations and invalid events.'),
    'B02': dict(name='Interleaved trigger counter', source='B01.json', status='repaired',
        review='Qwen4 used agent name length in place of index, never advanced the counter in solve '
        'and mixed supplied and computed trigger values. Compute trigger from visible offset, index '
        'and shared counter, with a four-state cycle. Ask for agent 0 and its actual checkpoints.',
        validation='Compute counter by trigger rank and target state via longest admissible subsequence.',
        difficulty='Agent count, number of target triggers, interleaved peer triggers and passive queries.')
}

FRONT = ('empty', 'A', 'B', 'C')


def _rotate(symbol, shift):
    return 'empty' if symbol == 'empty' else 'ABC'[('ABC'.index(symbol) + shift) % 3]


def _responses(batch, cap, inputs):
    """Compute the station transfer function for all possible incoming fronts."""
    outputs = []
    for incoming in inputs:
        row = [] if incoming == 'empty' else [incoming]
        for op, _, token in batch:
            if op == 'duplicate' and row and len(row) < cap:
                row.append(row[0])
            if op == 'spawn' and len(row) < cap:
                row.append(token)
            if op == 'process' and row:
                row.pop(0)
        outputs.append(row[0] if row else 'empty')
    return outputs


def make(g, rng, level, noise):
    if g == 'B01':
        n = level + 2
        cap = rng.choice([2, 3]) if level > 1 else 2
        events = [['spawn', 0, rng.choice('ABC')]]
        possibilities = list(FRONT)
        for i in range(n):
            # No suffix should erase every dependency on the front at station 0.
            # Reject constant maps before applying them to this case's actual queue.
            weights = [3, 5, 2] if i == 0 else ([4, 3, 2] if rng.random() < .25 else [0, 1, 3])
            while True:
                batch = []
                for _ in range(level+1):
                    op = rng.choices(['spawn', 'process', 'duplicate'], weights=weights)[0]
                    batch.append([op, i, rng.choice('ABC') if op == 'spawn' else '-'])
                new = _responses(batch, cap, possibilities)
                if i == 0 or len(set(new)) > 1:
                    break
            if i > 0:
                possibilities = new
            events.extend(batch)
            if i + 1 < n:
                shift = rng.randint(1, 2)
                events.append(['advance', i, shift])
                possibilities = [_rotate(x, shift) for x in possibilities]
        for _ in range(noise * 2):
            events.insert(rng.randrange(len(events)+1), ['spawn', n+rng.randrange(2), rng.choice('ABC')])
        return dict(stations=n, capacity=cap, events=events)
    if g == 'B02':
        n = level + 1
        events = []
        initial = [rng.randrange(4) for _ in range(n)]
        for _ in range(level + 2):
            for _ in range(rng.randint(1, 4)):
                i = rng.randrange(1, n)
                events.append(['trigger', i, rng.randrange(4)])
                if rng.random() < .3:
                    events.append(['reset', i, '-'])
            events.append(['trigger', 0, rng.randrange(4)])
        for _ in range(noise * 3):
            events.insert(rng.randrange(len(events)+1), ['query', rng.randrange(n), '-'])
        return dict(initial=initial, events=events)
    raise KeyError(g)


def rules(g):
    return {
        'B01': 'There are stations numbered 0 through stations minus 1. Each starts with an empty '
        'queue of the given capacity. Read [operation,station,argument] events in order, ignoring '
        'unknown stations. Spawn appends the argument token. Duplicate appends a copy of the front. '
        'Process removes the front. Advance moves the front to the back of the next station '
        '(number plus one), shifting the moved token forward by the argument on cycle A,B,C,A. '
        'Any event needing a missing front or destination, or appending to a '
        'full queue, does nothing. A dash is an unused argument.',
        'B02': 'Agents are numbered from 0 in initial, which gives their starting states. '
        'Process [operation,agent,offset] events in order. The shared counter starts at 0. For '
        'each trigger compute (counter + agent number + offset) modulo 4. If that equals the '
        'addressed agent’s next state in cycle 0,1,2,3,0, move that agent to it. Otherwise leave '
        'it unchanged. Then increment the shared counter by 1 even on a miss. Reset restores '
        'only the addressed agent to its initial state. Query changes nothing. Neither reset '
        'nor query affects the counter. A dash is an unused argument.'
    }[g]


def _conveyor(case):
    buffers = [[] for _ in range(case['stations'])]
    cap = case['capacity']
    out = []
    prior = []
    for op, i, token in case['events']:
        if not 0 <= i < len(buffers):
            continue
        q = buffers[i]
        if op == 'spawn':
            if len(q) < cap:
                q.append(token)
        elif op == 'duplicate':
            if q and len(q) < cap:
                q.append(q[0])
        elif op == 'process':
            if q:
                q.pop(0)
        elif op == 'advance':
            out.append(node(f'front{i}', f'What is at the front of station {i} just before its advance?',
                            FRONT, q[0] if q else 'empty', prior))
            prior = [f'front{i}']
            if q and i+1 < len(buffers) and len(buffers[i+1]) < cap:
                buffers[i+1].append(_rotate(q.pop(0), token))
        else:
            raise ValueError(op)
    final = buffers[-1]
    out.append(node('result', 'What is at the front of the highest numbered valid station at the end?',
                    FRONT, final[0] if final else 'empty', prior))
    out.append(node('topic', 'How many process instructions are listed, modulo 4?',
                    range(4), sum(e[0] == 'process' for e in case['events']) % 4))
    return out


def _agents(case):
    events = case['events']
    count = sum(e[:2] == ['trigger', 0] for e in events)
    states = case['initial'][:]
    counter = idx = 0
    out = []
    for op, agent, offset in events:
        if op == 'trigger':
            signal = (counter + agent + offset) % 4
            if signal == (states[agent] + 1) % 4:
                states[agent] = signal
            if agent == 0:
                idx += 1
                out.append(node(f'c{idx}', f'What is the counter modulo 4 just before trigger number {idx} '
                                'for agent 0?', range(4), counter % 4,
                                [f'c{idx-1}'] if idx > 1 else []))
                final = idx == count
                question = ('Which state is agent 0 in at the end?' if final else
                            f'Which state is agent 0 in just after its trigger number {idx}?')
                out.append(node('result' if final else f's{idx}', question, range(4), states[0],
                                [f'c{idx}', *([f's{idx-1}'] if idx > 1 else [])]))
            counter += 1
        elif op == 'reset':
            assert agent != 0
            states[agent] = case['initial'][agent]
        else:
            assert op == 'query'
    out.append(node('topic', 'How many reset instructions are listed, modulo 4?',
                    range(4), sum(e[0] == 'reset' for e in events) % 4))
    return out


def solve(g, case):
    return {'B01': _conveyor, 'B02': _agents}[g](case)


def paraphrase(g, case):
    return {
        'B01': 'After the full event list, what is first in the last station’s queue, if anything?',
        'B02': 'After processing the entire log, where does the first agent (number 0) finish in its cycle?'
    }[g]


def mutate(g, case):
    alt = deepcopy(case)
    if g == 'B02':
        # Complement match/miss at the final target trigger.
        event = next(e for e in reversed(alt['events']) if e[:2] == ['trigger', 0])
        trace = _agents(case)
        prev, count = (int(n['answer']) for n in trace[-4:-2])
        matching = (prev + 1 - count) % 4
        event[2] = matching if event[2] != matching else (matching + 1) % 4
        return alt
    if g == 'B01':
        original = _conveyor(case)[-2]['answer']
        for event in alt['events']:
            op, _, token = event
            if op not in ('spawn', 'advance'):
                continue
            for choice in ('ABC' if op == 'spawn' else (1, 2)):
                event[2] = choice
                if _conveyor(alt)[-2]['answer'] != original:
                    return alt
            event[2] = token
        return None
    raise KeyError(g)
