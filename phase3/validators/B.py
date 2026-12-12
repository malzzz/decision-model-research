"""Independent solutions to the temporal tasks from the supplied event rows."""


def _conveyor(case):
    # Partition the feed by station. Each receives at most one input transfer,
    # strictly before its local work. Model the queue as a bounded word.
    n, cap = case["stations"], case["capacity"]
    out = {}
    incoming = ""
    last = -1
    for station in range(n):
        rows = [(t, op, x) for t, (op, i, x) in enumerate(case["events"]) if i == station]
        if station < n - 1:
            last_row = rows.pop()
            assert last_row[1] == "advance" and last_row[0] > last
        queue = incoming
        for t, op, x in rows:
            assert last < t and (station == n - 1 or t < last_row[0])
            queue = {"spawn": queue + x, "duplicate": queue + queue[:1], "process": queue[1:]}[op][:cap]
        incoming = queue[:1]
        if station < n - 1:
            incoming = incoming.translate(str.maketrans("ABC", {1: "BCA", 2: "CAB"}[last_row[2]]))
            last = last_row[0]
            out[f"front{station}"] = queue[:1] or "empty"
        else:
            out["result"] = incoming or "empty"
    out["topic"] = [op for op, i, x in case["events"]].count("process") % 4
    return out


def _agents(case):
    # A trigger contributes iff it extends the cyclic prefix of required signal
    # values. Longest admissible subsequence gives the greedy automaton's progress.
    initial = case["initial"][0]
    assert not any(op == "reset" and i == 0 for op, i, x in case["events"])
    triggers = [(i, x) for op, i, x in case["events"] if op == "trigger"]
    sequence = [(rank % 4, (rank + x) % 4) for rank, (i, x) in enumerate(triggers) if i == 0]
    out = {}
    lengths = {0}
    for j, (residue, signal) in enumerate(sequence, 1):
        lengths = lengths | {k + 1 for k in lengths if (initial + k + 1) % 4 == signal}
        out[f"c{j}"] = residue
        out[f"s{j}"] = (initial + max(lengths)) % 4
    out["result"] = out.pop(f"s{len(sequence)}")
    out["topic"] = [op for op, i, x in case["events"]].count("reset") % 4
    return out


_oracles = {}


def check(g, case):
    if g in _oracles:
        return _oracles[g](case)
    return {"B01": _conveyor, "B02": _agents}[g](case)


def _ledger(c):
    events = c["events"]
    assert sorted(events, key=lambda e: e[0]) == events
    result = {}
    for k in "ABC":
        feed = [row for row in events if row[1] == k]
        placed = [i for i, e in enumerate(feed) if e[2] == "P"]
        at = 0
        idx = "none"
        status = "ABSENT"
        for attempt, i in enumerate(placed, 1):
            if i < at:
                continue
            idx = attempt
            end = feed[i][3]
            status = "EXPIRED"
            at = len(feed)
            for j in range(i + 1, len(feed)):
                if feed[j][0] >= end:
                    at = j
                    break
                if feed[j][2] != "P":
                    status = {"C": "HELD", "X": "RELEASED"}[feed[j][2]]
                    at = j + 1
                    break
        result[f"p{k}"] = idx
        result[f"s{k}"] = status
    result["result"] = 3 - sum(result[f"s{k}"] in ("ABSENT", "EXPIRED") for k in "ABC")
    result["topic"] = [e[2] for e in events].count("X") % 4
    return result


def _ladder(c):
    out = {}
    for k in c["priority"]:
        times = c["requests"][k]
        assert sorted(times) == times
        counts = [
            n for n in range(min(3, len(times)) + 1) if all(t < 8 + i for i, t in enumerate(times[:n]))
        ]
        out[k] = 8 + max(counts)
    out["result"] = min(c["priority"], key=lambda k: (-out[k], c["priority"].index(k)))
    out["topic"] = sum(t == 8 for seq in c["requests"].values() for t in seq) % 4
    return out


_oracles.update(B03=_ledger, B04=_ladder)


def _loom(c):
    auth, x = c["initial"]["m"]
    feed = [[op for k, op in step if k == "m"] for step in c["steps"]]
    stop = next((i for i, row in enumerate(feed) if "seal" in row), len(feed))
    out = {}
    for i, row in enumerate(feed):
        if i:
            out[f"a{i}"] = ("sealed " if i > stop else "open ") + auth
        if i <= stop and auth == "A":
            before = row[: row.index("seal")] if "seal" in row else row
            for op in before:
                if op in ("+", "-"):
                    x = {"+": [1, 2, 3, 3], "-": [0, 0, 1, 2]}[op][x]
        if i < stop:
            auth = ("A" if "grant" in row else "R") if auth == "R" else ("R" if "revoke" in row else "A")
        out[f"p{i + 1}"] = x
    out["result"] = out.pop(f"p{len(feed)}")
    out["topic"] = [op for step in c["steps"] for _, op in step].count("grant") % 4
    return out


def _tower(c):
    from collections import defaultdict

    calendar = defaultdict(dict)
    out = {}
    last = -1
    for j, (t, op, person, tower, span) in enumerate([*c["events"], c["closing"]]):
        assert t >= last
        last = t
        current = calendar[t]
        if j == len(c["events"]):
            assert t == 8 and tower == "X" and op == "take"
            out.update({k: current.get(k, "vacant") for k in "XY"})
        if op == "take":
            if person in current.values() or tower in current:
                continue
            start = t
        elif current.get(tower) == person:
            start = t
            while calendar[start].get(tower) == person:
                if op == "end":
                    del calendar[start][tower]
                start += 1
            if op == "end":
                continue
        else:
            continue
        for tick in range(start, start + span):
            assert tower not in calendar[tick] and person not in calendar[tick].values()
            calendar[tick][tower] = person
    out["result"] = calendar[8].get("X", "vacant")
    out["topic"] = [r[1] for r in c["events"]].count("renew") % 4
    return out


_oracles.update(B05=_loom, B06=_tower)


def _ancestry(c):
    writes = {row[0]: row for row in c["writes"]}
    reach = {(p, x) for x, row in writes.items() for p in row[-1]}
    assert all(writes[x][2] < writes[y][2] for x, y in reach)
    for k in writes:
        incoming = {x for x, y in reach if y == k}
        outgoing = {y for x, y in reach if x == k}
        reach.update((x, y) for x in incoming for y in outgoing)
    one, two = sorted((k for k, r in writes.items() if r[3] == "K"), key=lambda k: writes[k][2])
    cut = [x for x in (one, two) if writes[x][2] <= c["T"]]
    maximal = [x for x in cut if not any((x, y) in reach for y in cut)]

    def name(ids):
        return "both" if len(ids) == 2 else ids[0] + " only" if ids else "neither"

    ancestors = [label for source, label in [(one, "earlier"), ("O", "O")] if (source, two) in reach]
    options = [writes[x][4] for x in maximal]
    return dict(
        cut=name(cut),
        anc=name(ancestors),
        live=name(maximal),
        result={0: "EMPTY", 1: next(iter(options), None), 2: "CONFLICT"}[len(options)],
        topic=[r[1] for r in c["writes"]].count(1) % 4,
    )


def _refresh(c):
    rows = [(t, i, op, v) for i, (t, op, k, v) in enumerate(c["events"]) if k == "X"]
    reads = [(t, i, v) for t, i, op, v in rows if op == "read"]
    explicit = [(t, i, v) for t, i, op, v in rows if op == "publish"]
    assert all(r[:2] < p[:2] for r in reads for p in explicit)
    out = dict(pub=max(explicit)[0] if explicit else "none", start="none", due="none")
    current = list(explicit)
    if reads:
        t, _, version = min(reads)
        out["start"], out["due"] = t, t + c["D"]
        if out["due"] <= 10:
            current.append((out["due"], -1, version))
    out["result"] = max(current)[2] if current else ("WAIT" if reads else "MISS")
    out["topic"] = [row[-1] for row in c["events"]].count("gold") % 4
    return out


_oracles.update(B07=_ancestry, B08=_refresh)


def heat_history(c):
    pulses = [(t, m) for t, k, m in c["pulses"] if k == "X"]
    assert len(dict(pulses)) == len(pulses) and sorted(pulses) == pulses
    time_map = dict(pulses)
    barrier = 5 + 3 * c["history"]
    energy = 0
    states = []
    for t in range(max(time_map) + 1):
        if t not in time_map:
            energy = max(0, energy - c["D"])
        else:
            energy += time_map[t]
            if energy >= barrier:
                energy = 0
                barrier += 3
            states.append((energy, (barrier - 5) // 3))
    out = {"result": states[-1][0]}
    for j in range(2, len(states), 2):
        out[f"h{j}"], out[f"f{j}"] = states[j - 1]
    return out


def _embers(c):
    out = {k: v % 4 for k, v in heat_history(c).items()}
    out["topic"] = [row[-1] for row in c["pulses"]].count(7) % 4
    return out


def streak_prefixes(c):
    taps = [(t, k) for t, k, op in c["events"] if op == "tap"]
    gaps = []
    for j, (time, k) in enumerate(taps):
        prev = [t for t, name in taps[:j] if name == k]
        gaps.append(time - (prev[-1] if prev else c["prior"][k]))

    def runs(n):
        pos = 0
        completed = 0
        while pos < n:
            fail = next((i for i in range(pos, n) if gaps[i] < [4, 3, 2, 1][(i - pos) // 3]), n)
            completed += (fail - pos) // 3
            if fail == n:
                return completed, n - pos
            pos = fail + 1
        return completed, 0

    out = dict(first=runs(3)[1], result=runs(len(taps))[0])
    out["past"], out["nine"] = runs(9)
    out["topic"] = [name for _, name in taps].count("a") % 4
    return out


def _streak(c):
    out = streak_prefixes(c)
    out["nine"] %= 4
    return out


_oracles.update(B09=_embers, B10=_streak)
