"""Independent solutions to the temporal tasks from the supplied event rows."""


def _conveyor(case):
    # Partition the feed by station. Each receives at most one input transfer,
    # strictly before its local work. Model the queue as a bounded word.
    n, cap = case['stations'], case['capacity']
    out = {}
    incoming = ''
    last = -1
    for station in range(n):
        rows = [(t, op, x) for t, (op, i, x) in enumerate(case['events']) if i == station]
        if station < n-1:
            last_row = rows.pop()
            assert last_row[1] == 'advance' and last_row[0] > last
        queue = incoming
        for t, op, x in rows:
            assert last < t and (station == n-1 or t < last_row[0])
            queue = {'spawn': queue+x, 'duplicate': queue+queue[:1], 'process': queue[1:]}[op][:cap]
        incoming = queue[:1]
        if station < n-1:
            incoming = incoming.translate(str.maketrans('ABC', {1:'BCA', 2:'CAB'}[last_row[2]]))
            last = last_row[0]
            out[f'front{station}'] = queue[:1] or 'empty'
        else:
            out['result'] = incoming or 'empty'
    out['topic'] = [op for op, i, x in case['events']].count('process') % 4
    return out


def _agents(case):
    # A trigger contributes iff it extends the cyclic prefix of required signal
    # values. Longest admissible subsequence gives the greedy automaton's progress.
    initial = case['initial'][0]
    assert not any(op == 'reset' and i == 0 for op, i, x in case['events'])
    triggers = [(i, x) for op, i, x in case['events'] if op == 'trigger']
    sequence = [(rank % 4, (rank+x) % 4) for rank, (i, x) in enumerate(triggers) if i == 0]
    out = {}
    lengths = {0}
    for j, (residue, signal) in enumerate(sequence, 1):
        lengths = lengths | {k+1 for k in lengths if (initial+k+1) % 4 == signal}
        out[f'c{j}'] = residue
        out[f's{j}'] = (initial+max(lengths)) % 4
    out['result'] = out.pop(f's{len(sequence)}')
    out['topic'] = [op for op, i, x in case['events']].count('reset') % 4
    return out


def check(g, case):
    return {'B01': _conveyor, 'B02': _agents}[g](case)
