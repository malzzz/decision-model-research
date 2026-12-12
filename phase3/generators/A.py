"""Associative and compositional tasks. Review and lineage for each design below."""

from copy import deepcopy
from common import node

# New designs group the case builder, visible rules, solver and twin operation.
_designs = {}

info = {
    "A01": dict(
        name="Reduced word selectors",
        source="A01.json",
        status="repaired",
        review="Qwen4 proposed stack cancellation followed by permutation composition. "
        "Doubling has no inverse at m=4 or 6, the trace reset every step and the proposed anchor "
        "was a constant rule. Use two invertible cycles on four points. Apply only the first "
        "survivor of each odd block so reduction matters. Ask for actual survivors and images.",
        validation="Recursive innermost pair removal plus inverse-image search over four possible outputs.",
        difficulty="Number and length of odd blocks, inactive insertions.",
    ),
    "A02": dict(
        name="Toroidal coordinates",
        source="A01.json",
        status="repaired",
        review="Keep Qwen4 movement and swap operator, distractors and wrap semantics. "
        "Grid sizes 3 and 4 exceeded four possible endpoints and the S-definition question "
        "was constant. Use row and column checkpoints joined by a final quadrant query on 4 by 4. "
        "Make swaps mandatory and drop identity-only segments.",
        validation="Reverse coordinate ancestry, count net displacement on each axis through swaps.",
        difficulty="Number of turns and translations on both axes, ignored operations and cells.",
    ),
}

SIGNS = ("+A", "-A", "+B", "-B")
QUADS = ("top left", "top right", "bottom left", "bottom right")


def _insert_noise(rng, rows, noise, options):
    for _ in range(noise * 2):
        row = rng.choice(rows)
        row.insert(rng.randrange(len(row) + 1), "~" + rng.choice(options))


def make(g, rng, level, noise):
    if g in _designs:
        return _designs[g].make(rng, level, noise)
    if g == "A01":
        blocks = []
        for _ in range(level + 1):
            symbols = [rng.choice(SIGNS) for _ in range(level * 2 - 1)]
            i = rng.randrange(len(symbols) + 1)
            x = rng.choice(SIGNS)
            blocks.append(symbols[:i] + [x, _inverse(x)] + symbols[i:])
        start = rng.randrange(4)
        _insert_noise(rng, blocks, noise, SIGNS)
        return dict(start=start, blocks=blocks)
    if g == "A02":
        start = [rng.randrange(4), rng.randrange(4)]
        rows = []
        for _ in range(level + 1):
            row = [rng.choice("RL"), rng.choice("UD")] + rng.choices("RLDU", k=level)
            rng.shuffle(row)
            rows.append(row)
        _insert_noise(rng, rows, noise, "RLDUS")
        path = rows[0].copy()
        for row in rows[1:]:
            path.extend(["S", *row])
        return dict(
            start=start,
            path=path,
            extra_cells=[[rng.randrange(4), rng.randrange(4)] for _ in range(noise)],
        )
    raise KeyError(g)


def _inverse(x):
    return ("-" if x[0] == "+" else "+") + x[1]


def rules(g):
    if g in _designs:
        return _designs[g].rules
    return {
        "A01": "Ignore symbols prefixed by ~. In each block separately, repeatedly remove adjacent "
        "opposite signs of the same letter (either order) until no more cancel. Each block has an odd "
        "active length. Starting at start, apply ONLY the first surviving symbol of each block, in "
        "block order. +A advances one place around cycle (0,1,2,3), +B around (0,2,3,1). "
        "A minus sign moves one place backwards in that cycle. Number blocks from 1.",
        "A02": "On a 4 by 4 grid, begin at start=[row,column], both numbered 0 to 3. Follow path "
        "in order. Ignore extra_cells and operations prefixed by ~. R increases column by one, L "
        "decreases it by one, D increases row by one, U decreases it by one. Both coordinates wrap "
        "modulo 4. S exchanges row and column. A leg consists of the moves between active swaps "
        "(include the initial and final stretches). Number legs from 1 and measure their endpoints "
        "before any following swap. Rows 0 and 1 are top, 2 and 3 bottom. Columns 0 and 1 are left, "
        "2 and 3 right.",
    }[g]


def _word(case):
    x = case["start"]
    out = []
    prior = []
    for i, block in enumerate(case["blocks"], 1):
        stack = []
        for sym in block:
            if sym.startswith("~"):
                continue
            if stack and stack[-1] == _inverse(sym):
                stack.pop()
            else:
                stack.append(sym)
        s = stack[0]
        out.append(
            node(
                f"s{i}",
                f"Which symbol survives first from the left in fully reduced block {i}?",
                SIGNS,
                s,
                value={"answer": s, "reduced": stack},
            )
        )
        cycle = [0, 1, 2, 3] if s[1] == "A" else [0, 2, 3, 1]
        x = cycle[(cycle.index(x) + (1 if s[0] == "+" else -1)) % 4]
        done = i == len(case["blocks"])
        key = "result" if done else f"x{i}"
        q = (
            "Which point is reached after all blocks?"
            if done
            else f"Which point is reached after block {i}?"
        )
        out.append(node(key, q, range(4), x, [*prior, f"s{i}"]))
        prior = [key]
    count = sum(s.endswith("A") for b in case["blocks"] for s in b)
    return [
        *out,
        node(
            "topic",
            "How many A symbols occur before cancellation, including inactive ones, modulo 4?",
            range(4),
            count % 4,
        ),
    ]


def _grid(case):
    r, c = case["start"]
    out = []
    leg = 1
    pr, pc = [], []
    for op in case["path"] + ["end"]:
        if op.startswith("~"):
            continue
        if op in ("S", "end"):
            out.extend(
                [
                    node(f"r{leg}", f"What is the row at the end of leg {leg}?", range(4), r, pr),
                    node(f"c{leg}", f"What is the column at the end of leg {leg}?", range(4), c, pc),
                ]
            )
            if op == "end":
                break
            pr, pc = [f"c{leg}"], [f"r{leg}"]
            r, c = c, r
            leg += 1
        elif op == "R":
            c = (c + 1) % 4
        elif op == "L":
            c = (c - 1) % 4
        elif op == "D":
            r = (r + 1) % 4
        elif op == "U":
            r = (r - 1) % 4
        else:
            raise ValueError(op)
    out.append(
        node(
            "result",
            "Which quadrant contains the endpoint of the full path?",
            QUADS,
            QUADS[2 * (r // 2) + c // 2],
            [f"r{leg}", f"c{leg}"],
        )
    )
    out.append(
        node(
            "topic",
            "How many R operations are listed including inactive ones, modulo 4?",
            range(4),
            sum(s.endswith("R") for s in case["path"]) % 4,
        )
    )
    return out


def solve(g, case):
    if g in _designs:
        return _designs[g].solve(case)
    return {"A01": _word, "A02": _grid}[g](case)


def paraphrase(g, case):
    if g in _designs:
        return _designs[g].paraphrase
    return {
        "A01": "Where does the complete sequence of first surviving symbols send the starting point?",
        "A02": "In which top/bottom and left/right region does the marker finish?",
    }[g]


def mutate(g, case):
    if g in _designs:
        return _designs[g].mutate(deepcopy(case))
    alt = deepcopy(case)
    if g == "A01":
        alt["start"] = (alt["start"] + 1) % 4
    elif g == "A02":
        alt["start"][0] = (alt["start"][0] + 2) % 4
    else:
        raise KeyError(g)
    return alt


class Relay:
    """A03. Follow addresses through a layered relation before joining the seal."""

    rules = (
        "Each page maps input IDs to output IDs. Begin at root on page 1. "
        "Follow one link on each page, in page order, then use the final ID to read tag. "
        "Apply seal to that tag to obtain a glyph. The separate list is disconnected "
        "from the pages. Links there can point back to themselves."
    )
    paraphrase = "Which glyph seals the tag of the record reached from root through every page?"
    ids = "KMTZ"
    tags = "abcd"
    glyphs = ("ring", "square", "cross", "diamond")

    @classmethod
    def make(cls, rng, level, noise):
        live = set(cls.ids)
        pages = []
        for _ in range(level + 1):
            while True:
                page = {k: rng.choice(cls.ids) for k in cls.ids}
                after = {page[k] for k in live}
                if len(after) >= 2:
                    break
            pages.append(page)
            live = after
        root = rng.choice(cls.ids)
        tag = dict(zip(cls.ids, rng.sample(cls.tags, 4)))
        seal = dict(zip(cls.tags, rng.sample(cls.glyphs, 4)))
        separate = [
            [f"U{i}", rng.choice([f"U{i}", None]), rng.choice(cls.tags)] for i in range(2 * noise)
        ]
        return dict(root=root, pages=pages, tag=tag, seal=seal, separate=separate)

    @classmethod
    def solve(cls, c):
        cur = c["root"]
        out = []
        parents = []
        for i, page in enumerate(c["pages"], 1):
            cur = page[cur]
            out.append(
                node(
                    f"h{i}",
                    f"Which ID is reached by following through page {i}, inclusive?",
                    cls.ids,
                    cur,
                    parents,
                )
            )
            parents = [f"h{i}"]
        tag = c["tag"][cur]
        out.append(node("tag", "What is the terminal record’s tag?", cls.tags, tag, parents))
        out.append(
            node(
                "result", "Which glyph follows from the root lookup?", cls.glyphs, c["seal"][tag], ["tag"]
            )
        )
        out.append(
            node(
                "topic",
                "What is the number of links to K across all pages modulo 4?",
                range(4),
                sum(x == "K" for p in c["pages"] for x in p.values()) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        # At least two different endpoint IDs are reachable by construction.
        goal = cls.solve(c)[-2]["answer"]
        for label in cls.ids:
            c["root"] = label
            if cls.solve(c)[-2]["answer"] != goal:
                return c
        raise AssertionError("constant relay")


class Closure:
    """A04. Synchronous rise to saturation followed by an activation-time join."""

    rules = (
        "The initial table gives integer levels at round 0. In each round, a node with one "
        "or more incoming edges from nodes already at 4 in the previous round rises by exactly "
        "one, capped at 4. Others stay unchanged. Edges are [source,destination]. A node activates "
        "the first round it reaches 4. The carry list maps activation round modulo 4 to a glyph, "
        "indexed from 0. The target is Z."
    )
    paraphrase = "Which carry glyph belongs to the first round when Z reaches level 4?"
    glyphs = ("flame", "snow", "cloud", "wave")

    @classmethod
    def make(cls, rng, level, noise):
        initial = {"root": 4}
        prev = ["root"]
        edges = []
        for j in range(1, level + 2):
            layer = [f"L{j}", f"R{j}"] if j <= level else ["Z"]
            for k in layer:
                initial[k] = rng.randrange(4)
                sources = prev if k in ("Z", f"L{j}") else [rng.choice(prev)]
                edges.extend([[p, k] for p in sources])
            prev = layer
        carry = rng.sample(cls.glyphs, 4)
        for j in range(noise):
            initial[f"D{j}"] = rng.randrange(4)
            edges.append([f"D{j}", f"R{rng.randint(1, level)}"])
        rng.shuffle(edges)
        return dict(initial=initial, edges=edges, carry=carry)

    @classmethod
    def solve(cls, c):
        st = dict(c["initial"])
        fired = {}
        for t in range(1, 4 * len(st) + 1):
            nxt = dict(st)
            for x, y in c["edges"]:
                if st[x] == 4 and st[y] < 4:
                    nxt[y] = st[y] + 1
                    if nxt[y] == 4:
                        fired[y] = t
            if st == nxt:
                break
            st = nxt
        # Computational order fixed by layer, independent of activation times.
        order = sorted((k for k in st if k[0] in "LR"), key=lambda k: (k[1:], k[0])) + ["Z"]
        out = []
        for k in order:
            parents = sorted(x for x, y in c["edges"] if y == k and x in fired)
            out.append(
                node(
                    k,
                    f"What is the activation round of {k} modulo 4?",
                    range(4),
                    fired[k] % 4,
                    parents,
                    value=fired[k],
                )
            )
        out.append(
            node(
                "result",
                "Which carry glyph applies to the target’s activation?",
                cls.glyphs,
                c["carry"][fired["Z"] % 4],
                ["Z"],
            )
        )
        out.append(
            node(
                "topic",
                "How many nodes start at level 0, modulo 4?",
                range(4),
                list(c["initial"].values()).count(0) % 4,
            )
        )
        return out

    @staticmethod
    def mutate(c):
        c["initial"]["Z"] = (c["initial"]["Z"] + 1) % 4
        return c


_designs.update(A03=Relay, A04=Closure)
info.update(
    A03=dict(
        name="Relay ledger",
        source="A03.json",
        status="repaired",
        review="The proposal exposed the live chain as sequential IDs and gave an irrelevant first tag "
        "as a dependency. Use four reusable addresses per page, require a nonconstant composed link, "
        "and join the terminal tag with a four-entry seal. Include isolated rows.",
        validation="Build each page’s inverse relation and recover the unique reachable end by backward search.",
        difficulty="Number of links before the terminal joins and disconnected table size.",
    ),
    A04=dict(
        name="Saturation clock",
        source="A03.json",
        status="repaired",
        review="Qwen4 sampled more symbols than the carry pool, returned a fixed symbol lookup instead "
        "of joining a computed value and underestimated the rounds bound. Retain synchronous saturation, "
        "add competing branches and join by first saturation round modulo 4. The reported full times "
        "matter at merges where comparing only residues would lose temporal ordering.",
        validation="Weighted shortest paths from active seeds give first threshold times independently.",
        difficulty="Number of layers with competing inputs, dormant extra supports.",
    ),
)


class Merge:
    rules = (
        "Leaves hold symbols with A=0, B=1, C=2, D=3. Each gate is [operator,input IDs]. "
        "Resolve its inputs first, then apply sum modulo 4 or bitwise XOR to their indices. "
        "Convert the resulting index back to a symbol. A shared gate has a single value "
        "wherever it is used. Only ancestors of root contribute."
    )
    paraphrase = "Which symbol does the final merge produce from the leaf table?"
    symbols = "ABCD"

    @classmethod
    def make(cls, rng, level, noise):
        leaves = {k: rng.choice(cls.symbols) for k in "uvw"}
        prior = list(leaves)
        gates = {}
        for i in range(level):
            leaves[f"t{i}"] = rng.choice(cls.symbols)
            layer = [f"n{i}{j}" for j in range(3)]
            sources = [f"t{i}"] + prior
            for j, name in enumerate(layer):
                gates[name] = [rng.choice(["sum", "xor"]), sources[j : j + 2]]
            prior = layer
        gates["root"] = [rng.choice(["sum", "xor"]), prior]
        for i in range(noise):
            leaves[f"p{i}"] = rng.choice(cls.symbols)
            gates[f"q{i}"] = [rng.choice(["sum", "xor"]), [f"p{i}", "v"]]
        return dict(leaves=leaves, gates=gates)

    @classmethod
    def solve(cls, c):
        val = {k: cls.symbols.index(s) for k, s in c["leaves"].items()}
        out = []

        def visit(k):
            if k in val:
                return val[k]
            op, inputs = c["gates"][k]
            total = 0
            for child in inputs:
                x = visit(child)
                total = (total + x) % 4 if op == "sum" else total ^ x
            val[k] = total
            question = "What symbol is at root?" if k == "root" else f"What symbol is at gate {k}?"
            out.append(
                node(
                    "result" if k == "root" else k,
                    question,
                    cls.symbols,
                    cls.symbols[total],
                    [i for i in inputs if i in c["gates"]],
                )
            )
            return total

        visit("root")
        out.append(
            node(
                "topic",
                "How many listed gates use sum, modulo 4?",
                range(4),
                sum(op == "sum" for op, _ in c["gates"].values()) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        # Leaf w has exactly one path, and both gate types are bijective in each input.
        c["leaves"]["w"] = cls.symbols[(cls.symbols.index(c["leaves"]["w"]) + 1) % 4]
        return c


_designs["A05"] = Merge
info["A05"] = dict(
    name="Merge algebra DAG",
    source="A05.json",
    status="repaired",
    review="Qwen4 sum returned an integer to symbol operations and XOR could exceed the five-symbol "
    "domain. Restrict to two-bit symbols and closed sum and XOR operators. Stagger the three parent "
    "sets so repeated commutative operators no longer evaluate the identical set. Replace static "
    "metadata probes with questions about each live gate.",
    validation="Topological dataflow from leaf symbols using explicit tables, including all decoy gates.",
    difficulty="Number of layers of shared dependencies and disconnected branches.",
)


class Schedule:
    rules = (
        "The project starts at time 0 with unlimited parallel workers. Tasks are [duration, "
        "prerequisite IDs]. A task can start when all its prerequisites have finished. No "
        "prerequisites means it can start at 0. Duration is uninterrupted. The project deadline "
        "is the earliest possible completion of task M. Keep that deadline when computing "
        "latest starts for ancestors of M. Total slack means latest start minus earliest start. "
        "For questions asking for a remainder, compute exact times first then reduce modulo 4."
    )
    paraphrase = "By how much could U1 start later than its earliest start without delaying M, modulo 4?"

    @staticmethod
    def make(rng, level, noise):
        # A fork was critical in most equal-duration pilot constructions. Wider
        # competing branch durations give nonzero slack at every depth.
        tasks = {
            k: [rng.randint(1, 10 if k in ("V0", "W0") else 4), []] for k in ("U0", "V0", "W0", "T0")
        }
        for i in range(1, level + 2):
            for k in "UVW":
                prev = [f"{k}{i - 1}"]
                if i == 1 and k == "U":
                    prev.append("T0")
                if i == 2 and k == "V":
                    prev.append("U1")
                tasks[f"{k}{i}"] = [rng.randint(1, 4), prev]
        tasks["M"] = [rng.randint(1, 4), [f"{k}{level + 1}" for k in "UVW"]]
        for j in range(noise):
            tasks[f"F{j}"] = [rng.randint(1, 4), []]
        keys = list(tasks)
        rng.shuffle(keys)
        return dict(tasks={k: tasks[k] for k in keys})

    @staticmethod
    def solve(c):
        tasks = c["tasks"]
        finish = {}
        out = []

        def forward(k):
            if k in finish:
                return finish[k]
            dur, parents = tasks[k]
            start = max((forward(p) for p in parents), default=0)
            finish[k] = start + dur
            if parents:
                ids = [f"ef{p}" for p in parents if tasks[p][1]]
                if k == "U1":
                    out.append(
                        node(
                            "early",
                            "What is U1’s earliest start modulo 4?",
                            range(4),
                            start % 4,
                            value=start,
                        )
                    )
                    ids = ["early"]
                out.append(
                    node(
                        f"ef{k}",
                        f"What is {k}’s earliest finish modulo 4?",
                        range(4),
                        finish[k] % 4,
                        ids,
                        value=finish[k],
                    )
                )
            return finish[k]

        deadline = forward("M")
        latest = {}

        def backward(k):
            if k in latest:
                return latest[k]
            kids = sorted(t for t, (_, ps) in tasks.items() if k in ps)
            end = min((backward(t) for t in kids), default=deadline)
            latest[k] = end - tasks[k][0]
            ids = [f"ls{t}" for t in kids] or ["efM"]
            out.append(
                node(
                    f"ls{k}",
                    f"What is {k}’s latest start modulo 4?",
                    range(4),
                    latest[k] % 4,
                    ids,
                    value=latest[k],
                )
            )
            return latest[k]

        slack = backward("U1") - (finish["U1"] - tasks["U1"][0])
        out.append(
            node(
                "result",
                "What is U1’s total slack modulo 4?",
                range(4),
                slack % 4,
                ["lsU1", "early"],
                value=slack,
            )
        )
        out.append(
            node(
                "topic",
                "How many listed tasks take just one time unit, modulo 4?",
                range(4),
                sum(d == 1 for d, p in tasks.values()) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        goal = cls.solve(c)[-2]["answer"]
        for k in sorted(c["tasks"]):
            d = c["tasks"][k][0]
            for x in range(1, 11 if k in ("V0", "W0") else 5):
                c["tasks"][k][0] = x
                if cls.solve(c)[-2]["answer"] != goal:
                    return c
            c["tasks"][k][0] = d
        return None


_designs["A06"] = Schedule
info["A06"] = dict(
    name="Parallel schedule slack",
    source="A15.json",
    status="repaired",
    review="Rejected A05 second proposal as another single-chain permutation task despite a claim "
    "of multi-parent behavior. A15 supplies a parallel schedule. Its solver depended on dictionary "
    "insertion order and treated slack as a prerequisite of finish. Use explicit precedence recursion "
    "and ask for total slack at a fork, making both forward and backward times relevant. Preserve "
    "exact times privately, ask for residues. Only M sets the deadline. Broaden competing branch "
    "durations after 179 of 270 development draws gave zero modulo 4.",
    validation="Enumerate weighted prerequisite paths into M. Longest prefix and suffix lengths "
    "give earliest finish, latest start and slack independently.",
    difficulty="Number of parallel stages, fork and merge constraints and independent tasks.",
)


class InverseTree:
    rules = (
        "Use nonzero residues 1, 2, 3, 4 modulo 5. Evaluate each [operator,left,right] "
        "expression. mul gives left times right. div gives left times the multiplicative "
        "inverse of right. neg gives minus left times right. pow gives the cube of left "
        "times right. Reduce each result modulo 5. A path such as LR means go left, then "
        "right from the root. X is one unknown leaf. Require the whole tree to equal target. "
        "The orphan fragments do not participate."
    )
    paraphrase = "Which replacement for X satisfies the root equation?"

    @staticmethod
    def make(rng, level, noise):
        def build(h, unknown):
            if h == 0:
                return "X" if unknown else rng.randint(1, 4)
            return [rng.choice(["mul", "div", "neg", "pow"]), build(h - 1, unknown), build(h - 1, False)]

        return dict(
            tree=build(level + 1, True),
            target=rng.randint(1, 4),
            orphans=[build(1, False) for _ in range(noise)],
        )

    @staticmethod
    def solve(c):
        out = []

        def forward(tree, path):
            if isinstance(tree, int):
                return tree
            op, left, right = tree
            a = forward(left, path + "L")
            b = forward(right, path + "R")
            value = {"mul": a * b, "div": a * pow(b, -1, 5), "neg": -a * b, "pow": a**3 * b}[op] % 5
            parents = [path + s for s, x in [("L", left), ("R", right)] if isinstance(x, list)]
            out.append(node(path, f"What value does subtree {path} have?", range(1, 5), value, parents))
            return value

        target = c["target"]
        tree = c["tree"]
        path = ""
        prior = []
        while tree != "X":
            op, left, right = tree
            b = forward(right, path + "R")
            quotient = target * pow(b, -1, 5) % 5
            target = {"mul": quotient, "div": target * b, "neg": -quotient, "pow": quotient**3}[op] % 5
            if isinstance(right, list):
                prior.append(path + "R")
            path += "L"
            if left == "X":
                out.append(
                    node(
                        "result", "Which value must the missing leaf X take?", range(1, 5), target, prior
                    )
                )
            else:
                out.append(
                    node(
                        path,
                        f"What value is required at subtree {path} to meet the target?",
                        range(1, 5),
                        target,
                        prior,
                    )
                )
            prior = [path]
            tree = left

        def count(t):
            return 0 if not isinstance(t, list) else int(t[0] == "div") + count(t[1]) + count(t[2])

        out.append(
            node(
                "topic",
                "How many div operators occur in the main tree, modulo 4?",
                range(4),
                count(c["tree"]) % 4,
            )
        )
        return out

    @staticmethod
    def mutate(c):
        c["target"] = c["target"] % 4 + 1
        return c


_designs["A07"] = InverseTree
info["A07"] = dict(
    name="Inverse expression tree",
    source="A07.json",
    status="redesigned",
    review="Qwen4 proposed a balanced mod-7 expression tree but used a different modulus for power "
    "and a forward root value similar to A05. Astra retained tree construction, disconnected "
    "fragments and reference subtree evaluation, changed to a four-element multiplicative group "
    "and required solving for a missing leaf by inverting operations. Cubing is self-inverse here.",
    validation="Try every candidate for X and evaluate the whole tree forward. Use exponent indices "
    "of the primitive root 2 to implement operators without the inverse formulas.",
    difficulty="Height of balanced tree, number of sibling subtrees and orphan count.",
)


class Rewrite:
    rules = (
        "Start from seed. Read rules as [pattern,replacement]. Scan the word from the left "
        "for the first position where a pattern matches. At that position take the first "
        "matching rule in list order. A question mark in the pattern matches any one symbol. "
        "Replace the matched pair with its single replacement symbol, then restart at the "
        "left. Stop when no rule matches. Number replacements from 1."
    )
    paraphrase = "What single symbol is left once no rule applies?"
    symbols = "ABCD"

    @staticmethod
    def fire(rules, seed):
        while len(seed) > 1:
            match = next(
                (
                    (i, r)
                    for i in range(len(seed) - 1)
                    for p, r in rules
                    if all(a == "?" or a == b for a, b in zip(p, seed[i : i + 2]))
                ),
                None,
            )
            if match is None:
                break
            i, r = match
            seed = seed[:i] + r + seed[i + 2 :]
            yield r, seed

    @classmethod
    def make(cls, rng, level, noise):
        for _ in range(200):
            pairs = [x + y for x in cls.symbols for y in cls.symbols if x != y]
            outputs = list(cls.symbols) * 3
            rng.shuffle(outputs)
            rules = [list(pair) for pair in zip(pairs, outputs)]
            rules.insert(0, ["?" + rng.choice(cls.symbols), rng.choice(cls.symbols)])
            seed = "".join(rng.choices(cls.symbols, k=level + 3))
            if len(list(cls.fire(rules, seed))) == len(seed) - 1:
                break
        else:
            raise RuntimeError("no single-symbol reduction")
        for i in range(noise):
            rules.insert(rng.randrange(len(rules) + 1), ["X" + cls.symbols[i], rng.choice(cls.symbols)])
        return dict(seed=seed, rules=rules)

    @classmethod
    def solve(cls, c):
        out = []
        prior = []
        for j, (sym, word) in enumerate(cls.fire(c["rules"], c["seed"]), 1):
            if len(word) == 1:
                out.append(
                    node("result", "Which symbol is the complete stable word?", cls.symbols, sym, prior)
                )
            else:
                out.append(
                    node(
                        f"r{j}",
                        f"Which symbol is inserted at replacement {j}?",
                        cls.symbols,
                        sym,
                        prior,
                        value={"answer": sym, "word": word},
                    )
                )
                prior = [f"r{j}"]
        assert out and out[-1]["key"] == "result"
        out.append(
            node(
                "topic",
                "How many A symbols occur in the initial seed, modulo 4?",
                range(4),
                c["seed"].count("A") % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        seed = c["seed"]
        original = cls.solve(c)[-2]["answer"]
        for i in range(len(seed)):
            for sym in cls.symbols:
                candidate = seed[:i] + sym + seed[i + 1 :]
                states = list(cls.fire(c["rules"], candidate))
                if len(states) == len(seed) - 1 and states[-1][0] != original:
                    c["seed"] = candidate
                    return c
        return None


_designs["A08"] = Rewrite
info["A08"] = dict(
    name="Cascade rewriting",
    source="A17.json",
    status="repaired",
    review="Rejected the second A07 proposal as another permutation problem. A17 supplies a "
    "rewrite cascade. Avoid the ambiguous replacement capture and candidates built from solutions. "
    "Use pair patterns, one wildcard priority rule and single-character replacements. Require "
    "complete reduction by length only. Each prerequisite probes the inserted symbol in the "
    "successive word state. The full word, not just that symbol, is the next computation’s input.",
    validation="Translate patterns to regular expressions. Find all first matches and minimize "
    "position then rule rank. Check every intermediate reduced word in tests.",
    difficulty="Number of reductions and unused rules containing X.",
)


class Seals:
    rules = (
        "Every named item has an unknown value in {0,1,2,3}. Every seal must hold modulo 4. "
        "A row [pin,a,null,t] asserts 3 times a equals t. A row [+,a,b,t] or [-,a,b,t] "
        "asserts a plus b or a minus b equals t, respectively. The target field names the item to recover."
    )
    paraphrase = "Which residue must target have for all seals to be satisfied?"

    @staticmethod
    def make(rng, level, noise):
        path = ["ash", "briar", "cove", "dune", "elm"][: level + 2]
        v = {k: rng.randrange(4) for k in path}
        seals = [["pin", path[0], None, 3 * v[path[0]] % 4]]
        for a, b in zip(path, path[1:]):
            if rng.randrange(2):
                a, b = b, a
            sign = rng.choice("+-")
            t = v[a] + v[b] if sign == "+" else v[a] - v[b]
            seals.append([sign, a, b, t % 4])
        for k in ("fern", "gate")[:noise]:
            seals.append(["pin", k, None, rng.randrange(4)])
        rng.shuffle(seals)
        return dict(target=path[-1], seals=seals)

    @staticmethod
    def solve(c):
        values = {a: 3 * t % 4 for op, a, b, t in c["seals"] if op == "pin"}
        source = {k: None for k in values}
        todo = [s for s in c["seals"] if s[0] != "pin"]
        while todo:
            op, a, b, t = next(s for s in todo if s[1] in values or s[2] in values)
            todo.remove([op, a, b, t])
            if a in values:
                values[b] = (t - values[a] if op == "+" else values[a] - t) % 4
                source[b] = a
            else:
                values[a] = (t - values[b] if op == "+" else t + values[b]) % 4
                source[a] = b
        path = [c["target"]]
        while source[path[-1]]:
            path.append(source[path[-1]])
        out = []
        for k in reversed(path):
            pars = [source[k]] if source[k] else []
            if k == c["target"]:
                out.append(node("result", "What is the target item’s value?", range(4), values[k], pars))
            else:
                out.append(node(k, f"Which value is assigned to {k}?", range(4), values[k], pars))
        out.append(
            node(
                "topic",
                "How many subtraction seals are listed, modulo 4?",
                range(4),
                sum(s[0] == "-" for s in c["seals"]) % 4,
            )
        )
        return out

    @staticmethod
    def mutate(c):
        seed = next(s for s in c["seals"] if s[:2] == ["pin", "ash"])
        seed[3] = (seed[3] + 1) % 4
        return c


class Spread:
    rules = (
        "Items are [label,weight]. Exclude the listed exempt labels. Split all other items "
        "into as many nonempty groups as the groups field specifies. Any grouping is allowed regardless of input "
        "order. A group costs its maximum weight minus its minimum, so singletons cost zero. "
        "Minimize the sum of group costs. Only the cost matters if tied. For gap questions, "
        "sort the included weights ascending and take differences between consecutive entries "
        "with multiplicity, keeping zero gaps. Rank gaps largest first including repeated ties. "
        "Apply any requested modulo operation only after computing the exact quantity."
    )
    paraphrase = (
        "What remainder does the least possible sum of within-group spreads leave on division by 4?"
    )

    @staticmethod
    def make(rng, level, noise):
        labels = rng.sample(
            ["ore", "slag", "tin", "zinc", "nickel", "brass", "lead", "quartz", "coal"], 9
        )
        n = 4 + level
        items = [[k, rng.randint(1, 12)] for k in labels[: n + noise]]
        rng.shuffle(items)
        return dict(groups=2 if level == 1 else 3, items=items, exempt=labels[n : n + noise])

    @staticmethod
    def solve(c):
        xs = sorted(w for k, w in c["items"] if k not in c["exempt"])
        # In sorted order put boundaries over the largest adjacent gaps. Any partition
        # omitting more than g-1 gaps would need at least g+1 different groups.
        gaps = sorted((b - a for a, b in zip(xs, xs[1:])), reverse=True)
        span = xs[-1] - xs[0]
        out = [
            node(
                "low", "What is the smallest included weight modulo 4?", range(4), xs[0] % 4, value=xs[0]
            ),
            node(
                "high",
                "What is the largest included weight modulo 4?",
                range(4),
                xs[-1] % 4,
                value=xs[-1],
            ),
            node(
                "span",
                "What is the spread of all included weights together modulo 4?",
                range(4),
                span % 4,
                ["low", "high"],
                value=span,
            ),
        ]
        parents = ["span"]
        cost = span
        for j in range(c["groups"] - 1):
            gap = gaps[j]
            cost -= gap
            parents.append(f"gap{j + 1}")
            out.append(
                node(
                    parents[-1],
                    f"What is the gap ranked {j + 1}, modulo 4?",
                    range(4),
                    gap % 4,
                    value=gap,
                )
            )
        out.append(
            node(
                "result",
                "What is the optimal total cost modulo 4?",
                range(4),
                cost % 4,
                parents,
                value=cost,
            )
        )
        out.append(
            node(
                "topic",
                "How many listed weights are odd, including exempt items, modulo 4?",
                range(4),
                sum(w % 2 for _, w in c["items"]) % 4,
            )
        )
        return out

    @classmethod
    def mutate(cls, c):
        base = cls.solve(c)[-2]["answer"]
        for row in c["items"]:
            if row[0] in c["exempt"]:
                continue
            old = row[1]
            for w in range(1, 13):
                row[1] = w
                if cls.solve(c)[-2]["answer"] != base:
                    return c
            row[1] = old
        return None


_designs.update(A09=Seals, A10=Spread)
info.update(
    A09=dict(
        name="Seal ledger",
        source="A09.json",
        status="repaired",
        review="Qwen4 shuffled the pin then read the last row, exposed values in the generated "
        "object, and proposed a chord edit that can make the equations inconsistent. Identify pins "
        "by kind. Triple is invertible modulo 4. Use a tree path with no shortcuts and independently "
        "pinned distractors. Ask for a single item and change a pin to preserve consistency.",
        validation="Enumerate all residue assignments for unpinned variables and assert exactly one satisfies all seals.",
        difficulty="Required propagation distance and additional pinned items.",
    ),
    A10=dict(
        name="Minimum split spread",
        source="A09.json",
        status="repaired",
        review="Qwen4 evaluated only contiguous cuts in the unsorted presentation, omitted exempt "
        "weights and assigned an invariant singleton question. Use the equivalent sorted cut solution "
        "for unrestricted grouping. Ask for optimal cost modulo 4 to avoid selecting among tied "
        "partitions. Probe actual gap and range computations with fixed residue options.",
        validation="Enumerate unrestricted unlabeled set partitions for cost and measure gaps by threshold crossings.",
        difficulty="Number of items, number of groups and exempt weights.",
    ),
)
