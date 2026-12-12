"""Source-level evidence and boundary checks."""

import unittest
import random
from generators import E
from validators import E as audit


class Evidence(unittest.TestCase):
    def test_proof_annotations(self):
        for i in range(180):
            for g in ["E01", "E02"]:
                c = E.make(g, random.Random(f"proof-{i}"), 1 + i % 3, i // 3 % 3)
                for case in (c, E.mutate(g, c)):
                    if case is None:
                        continue
                    n = {x["key"]: x["value"] for x in E.solve(g, case)}
                    if g == "E01":
                        self.assertEqual(n["result"]["witnesses"], audit.custody(case)[1])
                    else:
                        _, proofs, total, gap = audit.deposits(case)
                        self.assertEqual(n["result"]["proofs"], proofs)
                        self.assertEqual((n["total"], n["gap"]), (total, gap))

    def test_custody_boundaries(self):
        rows = [["B", "S1", 3, "open", "hold"], ["A", "S2", 3, "open", "hold"]]
        rows.extend(
            [
                [site, "S1", t, "sealed", "review"]
                for site, t in [("B", 1), ("B", 3), ("B", 0), ("B", 4), ("A", 2)]
            ]
        )
        case = dict(window=2, scans=rows)
        self.assertEqual(audit.custody(case)[1], {"S1": [[3, 1], [4, 1]], "S2": []})
        self.assertEqual(E.solve("E01", case)[-2]["answer"], "S1")

    def test_proof_membership(self):
        # With strict T=5, two deposits of 3 prove a breach but deposits of 2 and 3 do not.
        for amounts, expected in [
            ([2, 3], "no proof exists"),
            ([3, 3], "every proof"),
            ([3, 3, 3], "some but not every proof"),
            ([1, 3, 3], "no proof contains it"),
        ]:
            logs = [["I1", "deposit", "confirmed", "card", n, "alert"] for n in amounts]
            c = dict(threshold=5, marked=1, logs=logs)
            self.assertEqual(audit.check("E02", c)["result"], expected)
            self.assertEqual(E.solve("E02", c)[-2]["answer"], expected)

    def test_relay_permutation(self):
        c = E.make("E03", random.Random(304), 3, 2)
        original = audit.relay(c)["result"]
        for branch in c.values():
            branch["notes"].reverse()
        self.assertEqual(audit.relay(c)["result"], original)
        self.assertNotEqual(audit.relay(E.mutate("E03", c))["result"], original)

    def test_gate_priority(self):
        c = dict(
            entity="Bea",
            attribute="tint",
            gates=[[1, "Bea", "tint", 0], [2, "Dev", "tint", 0]],
            payloads=[[j, "Bea", "tint", [[1, 1]], [[1 if j != 1 else 2, 1]]] for j in (3, 2, 1)],
        )
        self.assertEqual(audit.gates(c)["result"], 2)
        self.assertEqual(E.solve("E04", c)[-2]["answer"], "2")
        c["gates"][0][3] = 1
        self.assertEqual(audit.gates(c)["result"], "none")

    def test_alias_redundancy_and_time(self):
        c = dict(
            signal="ALPHA",
            aliases={"ALPHA": "A1"},
            ticks=2,
            rows=[
                [1, "Start", "Lake", "ALPHA", 1, 1],
                [1, "Start", "Lake", "A1", 0, 2],
                [2, "Lake", "Hill", "A1", 2, 2],
                [2, "Lake", "Lake", "A1", 0, 1],
            ],
        )
        end = E.solve("E05", c)[-2]
        self.assertEqual(end["answer"], "Hill")
        self.assertEqual(end["value"]["paths"], {"Lake": [], "Hill": [[1, 3], [2, 3]]})
        audit.check_values("E05", c, E.solve("E05", c))

    def test_redundant_filters(self):
        c = dict(start="XIL", rows=[["X", "suffix"], ["I", "prefix"], ["X", "suffix"], ["X", "suffix"]])
        end = E.solve("E06", c)[-2]
        self.assertEqual(end["value"], dict(word="XIM", subsequences=[[1], [3], [4]]))
        audit.check_values("E06", c, E.solve("E06", c))

    def test_assignment_ink_ignored(self):
        c = E.make("E07", random.Random(708), 3, 2)
        original = audit.tags(c)["result"]
        c["memories"] = [r for r in c["memories"] if r[1] == "tag"]
        self.assertEqual(E.solve("E07", c)[-2]["answer"], original)
        self.assertNotEqual(audit.tags(E.mutate("E07", c))["result"], original)

    def test_latch_erasure(self):
        c = dict(
            source_bit=0,
            probe="A",
            marked=2,
            rows=[
                ["Source", "A", "opposite"],
                ["A", "Target", "same"],
                ["Source", "B", "same"],
                ["B", "Target", "opposite"],
            ],
        )
        self.assertEqual(audit.latch(c)[0]["result"], "1 still known")
        c["rows"][-1][-1] = "guess"
        self.assertEqual(E.solve("E08", c)[-2]["answer"], "1 now unknown")
        for i in range(90):
            case = E.make("E08", random.Random(i), 1 + i % 3, i // 3 % 3)
            self.assertEqual(sum(r[-1] == "guess" for r in case["rows"]), 2 + i // 3 % 3)

    def test_budget_tie(self):
        c = dict(
            budget=2,
            shards=[
                [2, "Start", "Red", 1, "elm"],
                [3, "Red", "End", 1, "oak"],
                [1, "Start", "Gold", 1, "elm"],
                [9, "Gold", "End", 1, "ash"],
                [4, "Start", "Blue", 2, "ash"],
                [5, "Blue", "End", 2, "elm"],
            ],
        )
        self.assertEqual(audit.budget(c)[0]["result"], "ash")
        self.assertEqual(E.solve("E09", c)[-2]["answer"], "ash")
        c["budget"] = 1
        self.assertEqual(E.solve("E09", c)[-2]["answer"], "none")

    def test_zero_mask_pair(self):
        c = dict(tag=5, fragments=[[5, 3], [9, 1], [1, 3], [2, 1]])
        self.assertEqual(audit.fragments(c)[1], dict(active=[1, 5, 9], answer=1, subsets=[[9]]))
        audit.check_values("E10", c, E.solve("E10", c))
