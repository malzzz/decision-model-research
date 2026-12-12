"""Out-of-sample program checks with throwaway seeds unrelated to release splits."""

import json
from random import Random
import unittest

from generators import A, B
from validators import A as va, B as vb


def distance(a, b):
    """Count substitutions. Changes to list or object structure are disallowed."""
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(distance(a[k], b[k]) for k in a)
    if isinstance(a, list):
        assert len(a) == len(b)
        return sum(distance(x, y) for x, y in zip(a, b))
    return int(a != b)


def answers(generator, validator, g, case):
    # Roundtrip with sorted keys to disallow reliance on any dictionary insertion order.
    data = json.loads(json.dumps(case, sort_keys=True))
    assert data == case
    trace = generator.solve(g, data)
    independent = validator.check(g, case)
    seen = {}
    for n in trace:
        k = n["key"]
        assert k not in seen and set(n["parents"]) <= seen.keys()
        assert len(n["options"]) == len(set(n["options"])) == 4
        assert n["answer"] == str(independent[k]) and n["answer"] in n["options"]
        seen[k] = {k}
        for par in n["parents"]:
            seen[k].update(seen[par])
    assert seen.keys() == independent.keys()
    assert seen["result"] == seen.keys() - {"topic"} and seen["topic"] == {"topic"}
    assert data == case
    if g == "A04":
        times = va.activation_times(data)
        assert all(n["value"] == times[n["key"]] for n in trace[:-2])
    if g == "A06":
        times = va.times(data)
        assert all(n["value"] == times[n["key"]] for n in trace[:-1])
    if g == "A08":
        assert [n["value"]["word"] for n in trace[:-2]] == [w for _, w in va.reductions(data)][:-1]
    if g == "A10":
        facts = va.spread_facts(data)
        assert all(n["value"] == facts[n["key"]] for n in trace[:-1])
    if g == "B09":
        facts = vb.heat_history(data)
        assert all(n["value"] == facts[n["key"]] for n in trace[:-1])
    if g == "B10":
        facts = vb.streak_prefixes(data)
        assert all(n["value"] == facts[n["key"]] for n in trace)
    return trace


def surface(nodes):
    """Twin interventions must not change what a question asks or offers."""
    return [(n["key"], n["question"], n["options"], n["parents"]) for n in nodes]


class ProcedureTests(unittest.TestCase):
    def test_programs(self):
        for gen, val in [(A, va), (B, vb)]:
            for g in gen.info:
                observed = set()
                mutations = 0
                for trial in range(180):
                    seed = f"ab-differential-v1-{g}-{trial}"
                    level, noise = 1 + trial % 3, (trial // 3) % 3
                    with self.subTest(g=g, trial=trial):
                        case = gen.make(g, Random(seed), level, noise)
                        original = answers(gen, val, g, case)
                        anchor = next(n for n in original if n["key"] == "result")
                        observed.add(anchor["answer"])
                        self.assertNotEqual(anchor["question"], gen.paraphrase(g, case))
                        twin = gen.mutate(g, case)
                        self.assertEqual(case, gen.make(g, Random(seed), level, noise))
                        if twin is None:
                            continue
                        mutations += 1
                        self.assertEqual(distance(twin, case), 1)
                        changed = answers(gen, val, g, twin)
                        self.assertEqual(surface(original), surface(changed))
                        self.assertNotEqual(
                            anchor["answer"], next(n["answer"] for n in changed if n["key"] == "result")
                        )
                self.assertEqual(len(observed), 4, g)
                self.assertGreater(mutations, 0, g)

    def test_nested_cancellation(self):
        data = dict(start=3, blocks=[["+A", "+B", "~+A", "-B", "-A", "+B"], ["-A"]])
        result = answers(A, va, "A01", data)
        self.assertEqual([n["answer"] for n in result[:-1]], ["+B", "1", "-A", "0"])

    def test_axis_swap_wrap(self):
        data = dict(start=[0, 3], path=["U", "R", "~S", "S", "D", "L"], extra_cells=[])
        result = answers(A, va, "A02", data)
        self.assertEqual([n["answer"] for n in result[:-1]], ["3", "0", "1", "2", "top right"])

    def test_overflow_fifo(self):
        data = dict(
            stations=2,
            capacity=2,
            events=[
                ["process", 0, "-"],
                ["spawn", 4, "C"],
                ["spawn", 0, "A"],
                ["duplicate", 0, "-"],
                ["spawn", 0, "B"],
                ["process", 0, "-"],
                ["advance", 0, 2],
                ["spawn", 1, "B"],
            ],
        )
        self.assertEqual(answers(B, vb, "B01", data)[-2]["answer"], "C")

    def test_counter_miss_and_wrap(self):
        data = dict(
            initial=[3, 1],
            events=[
                ["trigger", 0, 3],
                ["trigger", 1, 0],
                ["reset", 1, "-"],
                ["query", 0, "-"],
                ["trigger", 0, 2],
                ["trigger", 1, 1],
                ["trigger", 0, 1],
            ],
        )
        seq = answers(B, vb, "B02", data)
        self.assertEqual([n["answer"] for n in seq[:-1]], ["0", "3", "2", "0", "0", "1"])

    def test_inactive_data(self):
        for gen in (A, B):
            for g in sorted(gen.info):
                for level in (1, 2, 3):
                    for seed in range(30):

                        def central(noise):
                            data = gen.make(g, Random(seed), level, noise)
                            return [n for n in gen.solve(g, data) if n["key"] != "topic"]

                        self.assertEqual(central(0), central(2))

    def test_backward_relay(self):
        case = dict(
            root="K",
            pages=[dict(K="T", M="T", T="M", Z="T"), dict(K="M", M="K", T="Z", Z="K")],
            tag=dict(zip("KMTZ", "dcab")),
            seal=dict(zip("abcd", A.Relay.glyphs)),
            separate=[["U0", "U0", "a"]],
        )
        trace = answers(A, va, "A03", case)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["T", "Z", "b", "square"])

    def test_simultaneous_saturation(self):
        data = dict(
            initial=dict(root=4, L1=1, R1=1, Z=0, D0=0),
            edges=[["root", "L1"], ["root", "R1"], ["L1", "Z"], ["R1", "Z"], ["D0", "L1"]],
            carry=list(A.Closure.glyphs),
        )
        trace = answers(A, va, "A04", data)
        self.assertEqual([n["value"] for n in trace[:-2]], [3, 3, 7])
        self.assertEqual(trace[-2]["answer"], "wave")

    def test_merge_shared_and_unused(self):
        data = dict(
            leaves=dict(a="C", b="D", c="B"),
            gates=dict(
                shared=["xor", ["a", "b"]],
                x=["sum", ["shared", "b"]],
                y=["xor", ["shared", "c"]],
                root=["sum", ["x", "y", "shared"]],
                orphan=["sum", ["a", "b"]],
            ),
        )
        trace = answers(A, va, "A05", data)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["B", "A", "A", "B"])

    def test_expiry_before_confirm(self):
        c = dict(
            events=[
                [0, "A", "P", 3],
                [1, "A", "P", 8],
                [3, "A", "C", None],
                [3, "B", "P", 6],
                [3, "B", "X", None],
            ]
        )
        trace = answers(B, vb, "B03", c)
        self.assertEqual(
            [n["answer"] for n in trace[:-1]], ["1", "EXPIRED", "1", "RELEASED", "none", "ABSENT", "1"]
        )

    def test_renewal_tie_and_cap(self):
        c = dict(
            priority=list("LMJK"), requests=dict(J=[5, 6, 7, 8], K=[8, 8, 8], L=[7, 9, 9], M=[7, 8, 9])
        )
        trace = answers(B, vb, "B04", c)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["11", "8", "9", "11", "M"])

    def test_seal_cancels_grant(self):
        c = dict(
            initial={"m": ["R", 2]}, steps=[[["m", "grant"], ["m", "+"], ["m", "seal"]], [["m", "-"]]]
        )
        trace = answers(B, vb, "B05", c)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["2", "sealed R", "2"])

    def test_tower_lock_boundary(self):
        c = dict(
            events=[
                [4, "take", "a", "X", 4],
                [5, "take", "a", "Y", 4],
                [8, "renew", "a", "X", 1],
                [8, "take", "b", "Y", 2],
            ],
            closing=[8, "take", "b", "X", 3],
        )
        trace = answers(B, vb, "B06", c)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["vacant", "b", "vacant"])

    def test_parallel_schedule(self):
        data = dict(
            tasks=dict(U0=[1, []], T0=[3, []], U1=[2, ["U0", "T0"]], V0=[9, []], M=[2, ["V0", "U1"]])
        )
        trace = answers(A, va, "A06", data)
        self.assertEqual((trace[-2]["value"], trace[-2]["answer"]), (4, "0"))

    def test_inverse_of_cube(self):
        data = dict(tree=["pow", ["div", "X", 2], ["neg", 3, 1]], target=4, orphans=[])
        trace = answers(A, va, "A07", data)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["2", "3", "1"])

    def test_rewrite_precedence(self):
        c = dict(seed="AAB", rules=[["?B", "C"], ["AB", "A"], ["AC", "D"]])
        trace = answers(A, va, "A08", c)
        self.assertEqual([n["answer"] for n in trace[:-1]], ["C", "D"])

    def test_seal_right_operand(self):
        c = dict(seals=[["-", "u", "v", 1], ["pin", "v", None, 2], ["+", "u", "x", 0]], target="x")
        self.assertEqual(answers(A, va, "A09", c)[-2]["answer"], "1")

    def test_interleaved_equal_groups(self):
        c = dict(items=[["a", 1], ["b", 9], ["c", 1], ["d", 9], ["e", 4]], exempt=["e"], groups=2)
        self.assertEqual(answers(A, va, "A10", c)[-2]["value"], 0)

    def test_cross_key_ancestry(self):
        c = dict(
            T=3,
            writes=[
                ["W", 0, 1, "K", "red", []],
                ["O", 1, 1, "J", "red", []],
                ["r", 1, 2, "J", "red", ["W"]],
                ["V", 0, 3, "K", "blue", ["r"]],
            ],
        )
        self.assertEqual(answers(B, vb, "B07", c)[-2]["answer"], "blue")
        c["writes"][2][-1] = ["O"]
        self.assertEqual(answers(B, vb, "B07", c)[-2]["answer"], "CONFLICT")

    def test_cache_priority_and_join(self):
        c = dict(
            D=3, events=[[7, "read", "X", "gold"], [7, "read", "X", "blue"], [9, "publish", "X", "blue"]]
        )
        self.assertEqual(answers(B, vb, "B08", c)[-2]["answer"], "gold")
        c["events"][-1][0] = 10
        self.assertEqual(answers(B, vb, "B08", c)[-2]["answer"], "blue")

    def test_ember_idle_gap(self):
        c = dict(D=2, history=0, pulses=[[1, "X", 5], [2, "X", 6], [3, "Y", 2], [5, "X", 4], [6, "X", 2]])
        self.assertEqual(answers(B, vb, "B09", c)[-2]["value"], 0)

    def test_streak_floor_and_tie(self):
        c = dict(
            prior={"a": -6}, events=[[t, "a", "tap"] for t in [0, 4, 8, 11, 14, 17, 19, 21, 23, 24, 24]]
        )
        self.assertEqual(answers(B, vb, "B10", c)[-2]["value"], 3)
