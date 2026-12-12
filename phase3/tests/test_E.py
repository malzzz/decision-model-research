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
        rows.extend([[site, "S1", t, "sealed", "review"] for site, t in
                     [("B", 1), ("B", 3), ("B", 0), ("B", 4), ("A", 2)]])
        case = dict(window=2, scans=rows)
        self.assertEqual(audit.custody(case)[1], {"S1": [[3, 1], [4, 1]], "S2": []})
        self.assertEqual(E.solve("E01", case)[-2]["answer"], "S1")

    def test_proof_membership(self):
        # With strict T=5, two deposits of 3 prove a breach but deposits of 2 and 3 do not.
        for amounts, expected in [([2, 3], "no proof exists"), ([3, 3], "every proof"),
                                  ([3, 3, 3], "some but not every proof"), ([1, 3, 3], "no proof contains it")]:
            logs = [["I1", "deposit", "confirmed", "card", n, "alert"] for n in amounts]
            c = dict(threshold=5, marked=1, logs=logs)
            self.assertEqual(audit.check("E02", c)["result"], expected)
            self.assertEqual(E.solve("E02", c)[-2]["answer"], expected)
