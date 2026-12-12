"""Temporal tasks derived from the local independent Qwen4 design sessions."""

from copy import deepcopy
from common import node

# New designs group the case builder, visible rules, solver and twin operation.
_designs = {}

info = {
    "B01": dict(
        name="Conveyor buffers",
        source="B01.json",
        status="repaired",
        review="Qwen4 accessed event['station'] for advance events that lack it. Use uniform event "
        "tuples and the same FIFO, capacity, duplicate and invalid-station semantics. Ask about fronts "
        "at transfers instead of a variable-length buffer. A directed schedule makes earlier fronts "
        "real inputs to subsequent queues. Reject suffixes constant over all possible first transfers. "
        "Use per-transfer color shifts to distinguish transported colors. Overflow counts were not prerequisites.",
        validation="Station-wise immutable string reduction, including empty and full buffer cases.",
        difficulty="Length of the conveyor, batch capacity, local operations and invalid events.",
    ),
    "B02": dict(
        name="Interleaved trigger counter",
        source="B01.json",
        status="repaired",
        review="Qwen4 used agent name length in place of index, never advanced the counter in solve "
        "and mixed supplied and computed trigger values. Compute trigger from visible offset, index "
        "and shared counter, with a four-state cycle. Ask for agent 0 and its actual checkpoints. "
        "The pilot changed only the final trigger. Prefer initial-state or early trigger substitutions "
        "to test propagation through prerequisites, retaining the final-trigger fallback.",
        validation="Compute counter by trigger rank and target state via longest admissible subsequence.",
        difficulty="Agent count, number of target triggers, interleaved peer triggers and passive queries.",
    ),
}

FRONT = ("empty", "A", "B", "C")


def _rotate(symbol, shift):
    return "empty" if symbol == "empty" else "ABC"[("ABC".index(symbol) + shift) % 3]


def _responses(batch, cap, inputs):
    """Compute the station transfer function for all possible incoming fronts."""
    outputs = []
    for incoming in inputs:
        row = [] if incoming == "empty" else [incoming]
        for op, _, token in batch:
            if op == "duplicate" and row and len(row) < cap:
                row.append(row[0])
            if op == "spawn" and len(row) < cap:
                row.append(token)
            if op == "process" and row:
                row.pop(0)
        outputs.append(row[0] if row else "empty")
    return outputs


def make(g, rng, level, noise):
    if g in _designs:
        return _designs[g].make(rng, level, noise)
    if g == "B01":
        n = level + 2
        cap = rng.choice([2, 3]) if level > 1 else 2
        events = [["spawn", 0, rng.choice("ABC")]]
        possibilities = list(FRONT)
        for i in range(n):
            # No suffix should erase every dependency on the front at station 0.
            # Reject constant maps before applying them to this case's actual queue.
            weights = [3, 5, 2] if i == 0 else ([4, 3, 2] if rng.random() < 0.25 else [0, 1, 3])
            while True:
                batch = []
                for _ in range(level + 1):
                    op = rng.choices(["spawn", "process", "duplicate"], weights=weights)[0]
                    batch.append([op, i, rng.choice("ABC") if op == "spawn" else "-"])
                new = _responses(batch, cap, possibilities)
                if i == 0 or len(set(new)) > 1:
                    break
            if i > 0:
                possibilities = new
            events.extend(batch)
            if i + 1 < n:
                shift = rng.randint(1, 2)
                events.append(["advance", i, shift])
                possibilities = [_rotate(x, shift) for x in possibilities]
        for _ in range(noise * 2):
            events.insert(
                rng.randrange(len(events) + 1), ["spawn", n + rng.randrange(2), rng.choice("ABC")]
            )
        return dict(stations=n, capacity=cap, events=events)
    if g == "B02":
        n = level + 1
        events = []
        initial = [rng.randrange(4) for _ in range(n)]
        for _ in range(level + 2):
            for _ in range(rng.randint(1, 4)):
                i = rng.randrange(1, n)
                events.append(["trigger", i, rng.randrange(4)])
                if rng.random() < 0.3:
                    events.append(["reset", i, "-"])
            events.append(["trigger", 0, rng.randrange(4)])
        for _ in range(noise * 3):
            events.insert(rng.randrange(len(events) + 1), ["query", rng.randrange(n), "-"])
        return dict(initial=initial, events=events)
    raise KeyError(g)


def rules(g):
    if g in _designs:
        return _designs[g].rules
    return {
        "B01": "The stations field gives the number of stations, indexed from 0. Each starts with an empty "
        "queue of the given capacity. Read [operation,station,argument] events in order, ignoring "
        "unknown stations. Spawn appends the argument token. Duplicate appends a copy of the front. "
        "Process removes the front. Advance moves the front to the back of the next station "
        "(number plus one), shifting the moved token forward by the argument on cycle A,B,C,A. "
        "Any event needing a missing front or destination, or appending to a "
        "full queue, does nothing. A dash is an unused argument.",
        "B02": "Agents are numbered from 0 in initial, which gives their starting states. "
        "Process [operation,agent,offset] events in order. The shared counter starts at 0. For "
        "each trigger compute (counter + agent number + offset) modulo 4. If that equals the "
        "addressed agent’s next state in cycle 0,1,2,3,0, move that agent to it. Otherwise leave "
        "it unchanged. Then increment the shared counter by 1 even on a miss. Reset restores "
        "only the addressed agent to its initial state. Query changes nothing. Neither reset "
        "nor query affects the counter. A dash is an unused argument.",
    }[g]


def _conveyor(case):
    buffers = [[] for _ in range(case["stations"])]
    cap = case["capacity"]
    out = []
    prior = []
    for op, i, token in case["events"]:
        if not 0 <= i < len(buffers):
            continue
        q = buffers[i]
        if op == "spawn":
            if len(q) < cap:
                q.append(token)
        elif op == "duplicate":
            if q and len(q) < cap:
                q.append(q[0])
        elif op == "process":
            if q:
                q.pop(0)
        elif op == "advance":
            out.append(
                node(
                    f"front{i}",
                    f"What is at the front of station {i} just before its advance?",
                    FRONT,
                    q[0] if q else "empty",
                    prior,
                )
            )
            prior = [f"front{i}"]
            if q and i + 1 < len(buffers) and len(buffers[i + 1]) < cap:
                buffers[i + 1].append(_rotate(q.pop(0), token))
        else:
            raise ValueError(op)
    final = buffers[-1]
    out.append(
        node(
            "result",
            "What is at the front of the highest numbered valid station at the end?",
            FRONT,
            final[0] if final else "empty",
            prior,
        )
    )
    out.append(
        node(
            "topic",
            "How many process instructions are listed, modulo 4?",
            range(4),
            sum(e[0] == "process" for e in case["events"]) % 4,
        )
    )
    return out


def _agents(case):
    events = case["events"]
    count = sum(e[:2] == ["trigger", 0] for e in events)
    states = case["initial"][:]
    counter = idx = 0
    out = []
    for op, agent, offset in events:
        if op == "trigger":
            signal = (counter + agent + offset) % 4
            if signal == (states[agent] + 1) % 4:
                states[agent] = signal
            if agent == 0:
                idx += 1
                out.append(
                    node(
                        f"c{idx}",
                        f"What is the counter modulo 4 just before trigger number {idx} for agent 0?",
                        range(4),
                        counter % 4,
                        [f"c{idx - 1}"] if idx > 1 else [],
                    )
                )
                final = idx == count
                question = (
                    "Which state is agent 0 in at the end?"
                    if final
                    else f"Which state is agent 0 in just after its trigger number {idx}?"
                )
                out.append(
                    node(
                        "result" if final else f"s{idx}",
                        question,
                        range(4),
                        states[0],
                        [f"c{idx}", *([f"s{idx - 1}"] if idx > 1 else [])],
                    )
                )
            counter += 1
        elif op == "reset":
            assert agent != 0
            states[agent] = case["initial"][agent]
        else:
            assert op == "query"
    out.append(
        node(
            "topic",
            "How many reset instructions are listed, modulo 4?",
            range(4),
            sum(e[0] == "reset" for e in events) % 4,
        )
    )
    return out


def solve(g, case):
    if g in _designs:
        return _designs[g].solve(case)
    return {"B01": _conveyor, "B02": _agents}[g](case)


def paraphrase(g, case):
    if g in _designs:
        return _designs[g].paraphrase
    return {
        "B01": "After the full event list, what is first in the last station’s queue, if anything?",
        "B02": "After processing the entire log, where does the first agent (number 0) finish in its cycle?",
    }[g]


def mutate(g, case):
    if g in _designs:
        return _designs[g].mutate(deepcopy(case))
    alt = deepcopy(case)
    if g == "B02":
        trace = _agents(case)
        for row, col in [(alt["initial"], 0)] + [
            (e, 2) for e in alt["events"] if e[:2] == ["trigger", 0]
        ][:-1]:
            original = row[col]
            for shift in range(1, 4):
                row[col] = (original + shift) % 4
                if _agents(alt)[-2]["answer"] != trace[-2]["answer"]:
                    return alt
            row[col] = original
        # Complement match/miss at the final target trigger if the prior states coalesced.
        event = next(e for e in reversed(alt["events"]) if e[:2] == ["trigger", 0])
        prev, count = (int(n["answer"]) for n in trace[-4:-2])
        matching = (prev + 1 - count) % 4
        event[2] = matching if event[2] != matching else (matching + 1) % 4
        return alt
    if g == "B01":
        original = _conveyor(case)[-2]["answer"]
        for event in alt["events"]:
            op, _, token = event
            if op not in ("spawn", "advance"):
                continue
            for choice in "ABC" if op == "spawn" else (1, 2):
                event[2] = choice
                if _conveyor(alt)[-2]["answer"] != original:
                    return alt
            event[2] = token
        return None
    raise KeyError(g)


class Ledger:
    rules = (
        "Process [time,key,action,deadline] events in listed time order, using list order for "
        "ties. Each key starts ABSENT. Before each event a pending placement expires if its "
        "deadline has been reached, leaving EXPIRED. P opens a placement only if none is pending "
        "on that key. C confirms and closes a pending placement as HELD. X closes it as RELEASED. "
        "C or X without a pending placement does nothing. Their deadline field is unused. A new "
        "accepted P supersedes any earlier closed status. After the log wait for all remaining "
        "deadlines. A key with no accepted P stays ABSENT. Count P attempts per key from 1, "
        "including ignored attempts."
    )
    paraphrase = "How many of A, B and C end with a confirmed or released placement?"
    status = ("ABSENT", "EXPIRED", "HELD", "RELEASED")

    @staticmethod
    def make(rng, level, noise):
        events = []
        for k in "ABC" + "DE"[:noise]:
            for i in range(level + 1):
                t = rng.randrange(3) + 4 * i
                if i < 3 and rng.random() < 0.64:
                    events.append([t, k, "P", t + rng.randint(2, 7)])
                events.append([t + rng.randint(1, 7), k, rng.choice("CX"), None])
            # Ties among the three relevant keys must not depend on how
            # many independent distractors are generated afterwards.
            if k == "C":
                rng.shuffle(events)
        return dict(events=sorted(events, key=lambda e: e[0]))

    @classmethod
    def solve(cls, c):
        counts = {k: 0 for k in "ABCDE"}
        latest = counts.copy()
        active = {}
        statuses = {k: "ABSENT" for k in counts}
        for t, k, op, d in c["events"]:
            if k in active and t >= active[k]:
                statuses[k] = "EXPIRED"
                del active[k]
            if op == "P":
                counts[k] += 1
                if k not in active:
                    latest[k] = counts[k]
                    active[k] = d
            elif k in active:
                statuses[k] = "HELD" if op == "C" else "RELEASED"
                del active[k]
        for k in active:
            statuses[k] = "EXPIRED"
        out = []
        for k in "ABC":
            out.append(
                node(
                    f"p{k}",
                    f"Which P attempt on key {k} was accepted last?",
                    ["none", 1, 2, 3],
                    latest[k] or "none",
                )
            )
            out.append(
                node(f"s{k}", f"What is the final status of key {k}?", cls.status, statuses[k], [f"p{k}"])
            )
        total = sum(statuses[k] in ("HELD", "RELEASED") for k in "ABC")
        out.append(
            node(
                "result",
                "How many keys among A, B, C finish HELD or RELEASED?",
                range(4),
                total,
                ["sA", "sB", "sC"],
            )
        )
        out.append(
            node(
                "topic",
                "How many X events are listed in total, modulo 4?",
                range(4),
                sum(e[2] == "X" for e in c["events"]) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        orig = cls.solve(c)[-2]["answer"]
        for event in c["events"]:
            if event[2] == "P":
                old = event[3]
                for offset in range(2, 8):
                    event[3] = event[0] + offset
                    if cls.solve(c)[-2]["answer"] != orig:
                        return c
                event[3] = old
        return None


class Ladder:
    rules = (
        "Each task starts with deadline 8. Process its renewal requests in chronological order. "
        "The requests list contains their arrival times. A request strictly before the current "
        "deadline extends it by one up to a maximum deadline of 11. A request at or after the "
        "deadline does nothing. Equal-time requests are separate. Rank only the four tasks in "
        "priority by latest final deadline, breaking ties by earlier position in priority."
    )
    paraphrase = "Which ranked task has the furthest final deadline, using priority to break ties?"
    ids = "JKLM"

    @classmethod
    def make(cls, rng, level, noise):
        priority = rng.sample(cls.ids, 4)
        requests = {
            k: sorted(rng.choices(range(5, 12 + level), k=level + 2)) for k in cls.ids + "NO"[:noise]
        }
        return dict(priority=priority, requests=requests)

    @classmethod
    def solve(cls, c):
        out, ends = [], {}
        for key in cls.ids:
            deadline = 8
            for arrival in c["requests"][key]:
                if arrival < deadline:
                    deadline = min(11, deadline + 1)
            ends[key] = deadline
            out.append(node(key, f"What is task {key}’s final deadline?", range(8, 12), deadline))
        winner = max(c["priority"], key=ends.get)
        out.append(
            node("result", "Which task ranks first after all renewal requests?", cls.ids, winner, cls.ids)
        )
        out.append(
            node(
                "topic",
                "How many requests across all tasks arrive at time 8, modulo 4?",
                range(4),
                sum(ts.count(8) for ts in c["requests"].values()) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        orig = cls.solve(c)[-2]["answer"]
        for key in cls.ids:
            times = c["requests"][key]
            for i, old in enumerate(times):
                for x in range(
                    times[i - 1] if i else 5, (times[i + 1] if i + 1 < len(times) else 12) + 1
                ):
                    times[i] = x
                    if cls.solve(c)[-2]["answer"] != orig:
                        return c
                times[i] = old
        return None


_designs.update(B03=Ledger, B04=Ladder)
info.update(
    B03=dict(
        name="Hold and release",
        source="B13.json",
        status="repaired",
        review="B03.json looped without code. Qwen4 retry B13 supplies placement, confirmation, "
        "cancellation and strict expiry. Its B status did not determine A. Aggregate over three "
        "keys so statuses contribute, and expose last accepted attempt as a true prerequisite.",
        validation="Partition by key and jump across each accepted placement interval to first close.",
        difficulty="Placement attempts, competing closes, and interleaved keys outside the target set.",
    ),
    B04=dict(
        name="Renewal ladder",
        source="B13.json",
        status="repaired",
        review="B03.json looped without code. B13 retried with unconditional deadline sums and "
        "a reversed dependency. Restore the original timely-renewal condition and bound extensions. "
        "Use Qwen4’s latest-deadline task as anchor, with an explicit tie policy. Independent "
        "final deadlines give one layer of prerequisites.",
        validation="Check every candidate prefix against the deadlines implied by its request ranks.",
        difficulty="Requests per task, time range and unranked tasks.",
    ),
)


class Loom:
    rules = (
        "Each loom starts open (unsealed) at [authority, position]. Steps start at 1. Process "
        "[loom,action] in listed order. For unsealed looms, grant when authority is R schedules "
        "A for the next step. Revoke when A schedules R for the next step. Apply scheduled "
        "changes only between steps. Seal locks immediately for good, cancels any pending change "
        "and preserves current authority and position. Signed moves (+, -) immediately add "
        "or subtract one only if unsealed, currently A and the result stays within 0 to 3. "
        "All other actions have no effect."
    )
    paraphrase = "Where is m at the close of the entire event sequence?"
    states = ("open A", "open R", "sealed A", "sealed R")

    @classmethod
    def make(cls, rng, level, noise):
        initial = {k: [rng.choice("AR"), rng.randrange(4)] for k in "mn"}
        steps = []
        for j in range(level + 2):
            events = [["m", rng.choice("+-")], ["n", rng.choice(["grant", "revoke", "+", "-", "seal"])]]
            if rng.random() < 0.8:
                events.append(["m", rng.choice(["grant", "revoke"])])
            if rng.random() < (0.08 if j < level else 0.25):
                events.append(["m", "seal"])
            rng.shuffle(events)
            steps.append(events)
        for _ in range(noise * 2):
            step = rng.choice(steps)
            step.insert(
                rng.randrange(len(step) + 1), ["n", rng.choice(["grant", "revoke", "+", "-", "seal"])]
            )
        return dict(initial=initial, steps=steps)

    @classmethod
    def solve(cls, c):
        auth, pos = c["initial"]["m"]
        sealed = False
        out = []
        for j, step in enumerate(c["steps"], 1):
            pending = None
            for key, op in step:
                if key != "m" or sealed:
                    continue
                if op == "seal":
                    pending = None
                    sealed = True
                elif op == "grant" and auth == "R":
                    pending = "A"
                elif op == "revoke" and auth == "A":
                    pending = "R"
                elif op in ("+", "-") and auth == "A":
                    dest = pos + (1 if op == "+" else -1)
                    if 0 <= dest < 4:
                        pos = dest
            parents = [f"p{j - 1}", f"a{j - 1}"] if j > 1 else []
            if j == len(c["steps"]):
                out.append(node("result", "What is the final position of m?", range(4), pos, parents))
            else:
                out.append(
                    node(f"p{j}", f"What is the position of m after step {j}?", range(4), pos, parents)
                )
                auth = pending or auth
                label = ("sealed " if sealed else "open ") + auth
                out.append(
                    node(
                        f"a{j}",
                        f"How is m set at the start of step {j + 1}, before events?",
                        cls.states,
                        label,
                        parents[1:],
                    )
                )
        out.append(
            node(
                "topic",
                "How many grant actions occur across all looms, modulo 4?",
                range(4),
                sum(op == "grant" for step in c["steps"] for _, op in step) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        goal = cls.solve(c)[-2]["answer"]
        for pos in range(4):
            c["initial"]["m"][1] = pos
            if cls.solve(c)[-2]["answer"] != goal:
                return c
        return None


class Tower:
    towers = "XY"
    owners = ("vacant", "a", "b", "c")
    rules = (
        "Initially all towers are free. Process [tick,action,person,tower,duration] in listed "
        "chronological order, including ties. A take succeeds only if both tower and person "
        "are free. A lease covers the start tick up to but excluding start plus duration. "
        "A renew by the current holder on that tower adds duration to its end. An end by "
        "the current holder closes it immediately (ignore duration). Invalid actions do nothing. "
        "The closing take occurs at tick 8 after all listed events. Report immediately, "
        "before any more time elapses."
    )
    paraphrase = "Who, if anyone, occupies tower X just after the closing take?"

    @classmethod
    def make(cls, rng, level, noise):
        rows = []
        for t in range(8):
            for _ in range(1 + int(t % 3 < level - 1)):
                op = rng.choices(["take", "renew", "end"], weights=[6, 2, 2])[0]
                rows.append([t, op, rng.choice("abc"), rng.choice("XY"), rng.randint(1, 4)])
        close = rng.choice("abc")
        for _ in range(noise * 3):
            rows.append(
                [rng.randrange(9), rng.choice(["take", "renew", "end"]), "d", "Z", rng.randint(1, 4)]
            )
        return dict(events=sorted(rows, key=lambda e: e[0]), closing=[8, "take", close, "X", 3])

    @classmethod
    def solve(cls, c):
        leases = []
        for t, op, name, tower, d in c["events"]:
            current = [e for e in leases if e[2] <= t < e[3]]
            both = [e for e in current if e[:2] == [name, tower]]
            if op == "take" and all(e[0] != name and e[1] != tower for e in current):
                leases.append([name, tower, t, t + d])
            elif both and op == "renew":
                both[0][3] += d
            elif both and op == "end":
                both[0][3] = t
        owners = {tower: actor for actor, tower, t, end in leases if t <= 8 < end}
        out = []
        for tower in cls.towers:
            out.append(
                node(
                    tower,
                    f"Who holds {tower} at tick 8 immediately before the closing take?",
                    cls.owners,
                    owners.get(tower, "vacant"),
                )
            )
        actor = c["closing"][2]
        if "X" not in owners and actor not in owners.values():
            owners["X"] = actor
        out.append(
            node(
                "result",
                "Who holds X immediately after the closing take?",
                cls.owners,
                owners.get("X", "vacant"),
                cls.towers,
            )
        )
        out.append(
            node(
                "topic",
                "How many renewal attempts are listed in total, modulo 4?",
                range(4),
                sum(row[1] == "renew" for row in c["events"]) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        goal = cls.solve(c)[-2]["answer"]
        for row in c["events"]:
            if row[3] not in cls.towers:
                continue
            for k, choices in [(4, range(1, 5)), (2, "abc")]:
                before = row[k]
                for x in choices:
                    row[k] = x
                    if cls.solve(c)[-2]["answer"] != goal:
                        return c
                row[k] = before
        return None


_designs.update(B05=Loom, B06=Tower)
info.update(
    B05=dict(
        name="Delayed authority",
        source="B05.json",
        status="repaired",
        review="Qwen4 omitted initial state and mixed three cases in a form the solver could not "
        "read. Provide the initial values. Keep delayed authority and immediate seals. Use four "
        "positions and ask about start-of-step control state and end-of-step position.",
        validation="Find first seal, derive permissions by step from effective grants and revocations, "
        "then fold only permitted moves with a boundary table.",
        difficulty="Length of interleaved sequence and extra events on the other loom.",
    ),
    B06=dict(
        name="Exclusive tower lease",
        source="B05.json",
        status="repaired",
        review="Qwen4 allowed one person to hold two towers despite the one-lease rule. Check "
        "both identity and tower. Collapse synonymous grant and take. Use two occupancy questions "
        "before a closing request whose legality depends on both towers. No deeper prerequisite.",
        validation="Discrete occupancy calendar with explicit per-tick exclusion and renewal checks.",
        difficulty="Competing events per tick and an independent tower/person distractor.",
    ),
)


class Ancestry:
    rules = (
        "Writes are [ID,site,tick,key,value,parent IDs]. Causality follows only the listed "
        "parents, transitively, across keys and sites. Every parent has smaller tick. The cut "
        "contains writes at tick T or earlier. Within a key, a cut write is live if no other "
        "cut write to that same key descends from it. Read EMPTY with no live write, the "
        "stored value with one, or CONFLICT with several even for equal values. W and V are "
        "the only writes to key K. Earlier and later refer to their ticks. O is a marker write."
    )
    paraphrase = "Immediately after the inclusive cut, what does a read of K return?"
    masks = ("neither", "W only", "V only", "both")

    @staticmethod
    def make(rng, level, noise):
        earlier, later = rng.sample("WV", 2)
        events = []

        def add(name, tick, key, parents):
            events.append([name, rng.randrange(3), tick, key, rng.choice(["red", "blue"]), parents])

        add(earlier, 1, "K", [])
        add("O", 1, "J", [])
        prev = [earlier, "O"]
        for i in range(1, level + 1):
            order = rng.sample("rs", 2)
            cur = [f"{x}{i}" for x in order]
            for name, p in zip(cur, prev):
                add(name, i + 1, "J", [p])
            prev = cur
        add(later, level + 2, "K", [p for p in prev if rng.randrange(2)])
        cut = rng.choices([0, level + 1, level + 2], weights=[1, 1, 3])[0]
        for i in range(noise):
            add(f"z{i}", level + 3 + i, "J", [later])
        rng.shuffle(events)
        return dict(T=cut, writes=events)

    @classmethod
    def solve(cls, c):
        ev = {e[0]: e for e in c["writes"]}

        def ancestors(k):
            result = set()
            for p in ev[k][5]:
                result.update({p}, ancestors(p))
            return result

        early, late = sorted("WV", key=lambda k: ev[k][2])
        scope = {k for k in "WV" if ev[k][2] <= c["T"]}
        causal = ancestors(late)
        which = cls.masks[int("W" in scope) + 2 * int("V" in scope)]
        roots = ["neither", "earlier only", "O only", "both"]
        ancestry = roots[int(early in causal) + 2 * int("O" in causal)]
        live = scope - causal if late in scope else scope
        active = cls.masks[int("W" in live) + 2 * int("V" in live)]
        result = "EMPTY" if not live else "CONFLICT" if len(live) > 1 else ev[next(iter(live))][4]
        return [
            node("cut", "Which K writes are in the cut?", cls.masks, which),
            node(
                "anc",
                "Ignoring the cut, which of the earlier K write and O are ancestors of the later K write?",
                roots,
                ancestry,
            ),
            node("live", "Which K writes are live at the cut?", cls.masks, active, ["cut", "anc"]),
            node(
                "result",
                "What is the readout of K at the cut?",
                ["EMPTY", "CONFLICT", "red", "blue"],
                result,
                ["live"],
            ),
            node(
                "topic",
                "How many writes does site 1 issue in the full log, modulo 4?",
                range(4),
                sum(row[1] == 1 for row in c["writes"]) % 4,
            ),
        ]

    @staticmethod
    def mutate(c):
        c["T"] = max(e[2] for e in c["writes"] if e[3] == "K") if not c["T"] else 0
        return c


class Refresh:
    rules = (
        "Each key has its own initially empty cache. Process [tick,action,key,version] in "
        "listed order. A read returns the current version if present. Otherwise it returns "
        "WAIT if a refresh is in flight, or MISS and launches one refresh if none is in flight. "
        "Only the launching read supplies the refresh version. That refresh publishes D ticks "
        "later, before listed events at that tick. A publish immediately writes the supplied "
        "version. Both kinds of publication overwrite any prior value without cancelling any "
        "pending refresh. There is no expiry. After listed events query X at tick 10, after "
        "any refresh landing at that tick."
    )
    paraphrase = "What response does the extra cache read of X receive at tick 10?"

    @staticmethod
    def make(rng, level, noise):
        delay = 4
        rows = []
        for t in range(9 - delay, 12 - delay):
            for _ in range(level):
                key = "X" if rng.random() < 1 - (0.5 if t == 7 else 0.78) ** (1 / level) else "Y"
                rows.append([t, "read", key, rng.choice(["blue", "gold"])])
        for t in range(8, 11):
            rows.append([t, "publish", "X" if rng.random() < 0.12 else "Y", rng.choice(["blue", "gold"])])
        for _ in range(noise * 3):
            rows.append(
                [rng.randrange(11), rng.choice(["publish", "read"]), "Z", rng.choice(["blue", "gold"])]
            )
        return dict(D=delay, events=sorted(rows, key=lambda r: r[0]))

    @staticmethod
    def solve(c):
        cache, flight = {}, {}
        first = published = "none"

        def advance(t):
            for key, (when, v) in list(flight.items()):
                if when <= t:
                    cache[key] = v
                    del flight[key]

        for t, op, k, v in c["events"]:
            advance(t)
            if op == "publish":
                cache[k] = v
                if k == "X":
                    published = t
            elif k not in cache and k not in flight:
                flight[k] = (t + c["D"], v)
                if k == "X":
                    first = t
        advance(10)
        landing = first + c["D"] if first != "none" else "none"
        response = cache.get("X", "WAIT" if "X" in flight else "MISS")
        return [
            node(
                "start",
                "At what tick does a listed read first launch an X refresh?",
                ["none", *range(9 - c["D"], 12 - c["D"])],
                first,
            ),
            node(
                "due",
                "At what tick is the X refresh from listed reads due to land?",
                ["none", 9, 10, 11],
                landing,
                ["start"],
            ),
            node(
                "pub",
                "At what tick is the last listed publish action on X?",
                ["none", 8, 9, 10],
                published,
            ),
            node(
                "result",
                "What does the final query of X return?",
                ["blue", "gold", "WAIT", "MISS"],
                response,
                ["due", "pub"],
            ),
            node(
                "topic",
                "How many listed actions specify gold across all keys, modulo 4?",
                range(4),
                sum(e[3] == "gold" for e in c["events"]) % 4,
            ),
        ]

    @classmethod
    def mutate(cls, c):
        base = cls.solve(c)[-2]["answer"]
        for row in c["events"]:
            if row[2] in "XY":
                old = row[2]
                row[2] = "Y" if old == "X" else "X"
                if cls.solve(c)[-2]["answer"] != base:
                    return c
                row[2] = old
        return None


_designs.update(B07=Ancestry, B08=Refresh)
info.update(
    B07=dict(
        name="Patch ancestry",
        source="B07.json",
        status="repaired",
        review="Qwen4 generated integer parent indices but used string keys in the solver. Use "
        "matching IDs, two focal writes, distinct cross-key paths and an explicit inclusive cut. "
        "Exclude off-cut distractors from causal scope. Two values plus empty and conflict fit "
        "four outcomes. The ancestry comparison can be irrelevant on cuts with too few writes.",
        validation="Compute reachability by iterative transitive closure, then enumerate maximal writes.",
        difficulty="Number of intervening parents and off-cut events.",
    ),
    B08=dict(
        name="Refresh window",
        source="B07.json",
        status="repaired",
        review="Qwen4 called an undefined refresh function and published after the read despite "
        "a publish-first rule. Use the launching read’s supplied version and land refreshes before "
        "ordinary events. Offer two versions, miss and wait. The launch and due ticks are related "
        "by a visible delay. Other reads coalesce without altering the payload.",
        validation="Find earliest X read analytically, then compare ranked explicit and refresh writes at query time.",
        difficulty="Number of same-tick read collisions and interleaved third-key requests.",
    ),
)


class Embers:
    rules = (
        "Each beacon starts with zero heat and the same prior number of fires given by history. Process [tick,beacon,magnitude] "
        "pulses in given chronological order. For that beacon alone, remove D units of heat "
        "for each idle tick strictly between its previous pulse and this pulse, stopping "
        "at zero. Then add magnitude. If heat reaches or exceeds 5 plus 3 times that beacon’s "
        "previous fire count, increment its count once and reset heat to zero. Ignore other "
        "beacons when measuring gaps. Number each beacon’s pulses from 1. Measure final heat immediately after the beacon’s "
        "last pulse. Use exact state throughout and take any requested remainder at the end."
    )
    paraphrase = "What remainder does X’s heat leave on division by 4 immediately after its last pulse?"

    @staticmethod
    def make(rng, level, noise):
        decay = rng.randint(1, 2)
        rows = []
        for key in "XY":
            t = 0
            for _ in range(2 * level + 2):
                t += rng.randint(1, 3)
                rows.append([t, key, rng.randint(1, 7)])
        history = rng.randrange(3)
        for t in rng.sample(range(1, 14), noise * 3):
            rows.append([t, "Z", rng.randint(1, 7)])
        return dict(D=decay, history=history, pulses=sorted(rows))

    @staticmethod
    def solve(c):
        heat = idx = 0
        fires = c["history"]
        length = sum(k == "X" for t, k, m in c["pulses"])
        last = None
        prior = []
        out = []
        for t, k, m in c["pulses"]:
            if k != "X":
                continue
            idx += 1
            if last is not None:
                heat = max(0, heat - c["D"] * (t - last - 1))
            last = t
            heat += m
            if heat >= 5 + 3 * fires:
                heat = 0
                fires += 1
            if idx % 2 == 0 and idx < length:
                out.append(
                    node(
                        f"h{idx}",
                        f"What is X’s heat after its pulse {idx}, modulo 4?",
                        range(4),
                        heat % 4,
                        prior,
                        value=heat,
                    )
                )
                out.append(
                    node(
                        f"f{idx}",
                        f"What is X’s cumulative fire count including history through pulse {idx}, modulo 4?",
                        range(4),
                        fires % 4,
                        prior,
                        value=fires,
                    )
                )
                prior = [f"h{idx}", f"f{idx}"]
        out.append(
            node("result", "What is the final heat of X modulo 4?", range(4), heat % 4, prior, value=heat)
        )
        out.append(
            node(
                "topic",
                "How many pulses across all beacons have magnitude 7, modulo 4?",
                range(4),
                sum(m == 7 for t, k, m in c["pulses"]) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        goal = cls.solve(c)[-2]["answer"]
        for row in c["pulses"]:
            if row[1] != "X":
                continue
            old = row[2]
            for m in range(1, 8):
                row[2] = m
                if cls.solve(c)[-2]["answer"] != goal:
                    return c
            row[2] = old
        return None


class Streak:
    rules = (
        "Events are [tick,identity,action], processed in listed order including ties. Ignore "
        "hold completely. Each tap is compared to the previous tap of that identity, even if "
        "it failed. One global streak starts at 0. The first tap of each identity "
        "uses the tick in prior as its previous tap. These prior ticks do not add to the streak. Taps qualify if their tick minus the previous tick of that identity is "
        "at least max(1, 4 minus the integer part of streak divided by 3), using the streak "
        "just before this tap. If qualified add one to the streak, otherwise reset it to zero. "
        "Every time it reaches a positive multiple of 3 count one milestone. Never reset the "
        "milestone count. Number taps from 1 across identities, skipping holds."
    )
    paraphrase = "How many times does a tap bring the global run to a positive multiple of three?"

    @staticmethod
    def make(rng, level, noise):
        ids = "abcd"[: level + 1]
        rows = []
        t = 0
        prior = {k: rng.randint(-6, 0) for k in ids}
        for _ in range(11):
            t += rng.randint(1, 5) if level == 1 else rng.randint(0, 4)
            rows.append([t, rng.choice(ids), "tap"])
        for _ in range(2 * noise):
            rows.append([rng.randint(0, t), rng.choice(ids), "hold"])
        return dict(events=sorted(rows, key=lambda e: e[0]), prior=prior)

    @staticmethod
    def solve(c):
        last = c["prior"].copy()
        streak = count = index = 0
        out = []
        for t, key, action in c["events"]:
            if action == "hold":
                continue
            index += 1
            limit = max(1, 4 - streak // 3)
            if t - last[key] >= limit:
                streak += 1
                if streak % 3 == 0:
                    count += 1
            else:
                streak = 0
            last[key] = t
            if index == 3:
                out.append(node("first", "What is the streak immediately after tap 3?", range(4), streak))
            if index == 9:
                out.append(
                    node(
                        "nine",
                        "What is the streak just after tap 9, modulo 4?",
                        range(4),
                        streak % 4,
                        ["first"],
                        value=streak,
                    )
                )
                out.append(
                    node(
                        "past",
                        "How many milestones have occurred through tap 9?",
                        range(4),
                        count,
                        ["first"],
                    )
                )
        out.append(
            node("result", "What is the total number of milestones?", range(4), count, ["past", "nine"])
        )
        out.append(
            node(
                "topic",
                "How many taps belong to a, modulo 4?",
                range(4),
                sum(k == "a" and op == "tap" for _, k, op in c["events"]) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        goal = cls.solve(c)[-2]["answer"]
        ids = sorted(c["prior"])
        for row in c["events"]:
            if row[2] != "tap":
                continue
            old = row[1]
            for key in ids:
                row[1] = key
                if cls.solve(c)[-2]["answer"] != goal:
                    return c
            row[1] = old
        return None


_designs.update(B09=Embers, B10=Streak)
info.update(
    B09=dict(
        name="Embers",
        source="B09.json",
        status="repaired",
        review="Qwen4 allowed negative idle lengths on simultaneous pulses and dust changed the "
        "previous-pulse time. Generate strictly increasing per-beacon times and put distractors "
        "on independent beacons. Include a prior count to avoid infeasible early options. Keep decay, "
        "rising thresholds and reset. Ask about successive "
        "heat and fire states rather than a first-fire timestamp that need not exist.",
        validation="Step through each clock tick, decaying on absent ticks and updating the threshold after discharge.",
        difficulty="Pulses per beacon, decay gaps and interleaved distractor pulses.",
    ),
    B10=dict(
        name="Gaps and streaks",
        source="B09.json",
        status="repaired",
        review="Keep Qwen4’s per-identity memory, global easing gate, milestone rule, inert holds "
        "and milestone count anchor. Use 11 taps at every level, broaden gaps at low identity count and "
        "seed previous ticks to allow four possible streaks after three taps. Checkpoints at taps 3 "
        "and 9 give variable histories. Use within-run "
        "checkpoints in place of a last milestone time that may be undefined. A failed tap still "
        "sets that identity’s last tick.",
        validation="Derive gaps separately for each identity, partition into maximal successful runs "
        "and sum integer milestones across runs.",
        difficulty="Number of competing identities, interleaving and ignored holds.",
    ),
)
