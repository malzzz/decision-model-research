"""Accounting edge cases using throwaway development seeds."""

import random
import unittest

from generators import C
from validators.C import check
from validators.ledger_checks import certify, exercise


class Accounting(unittest.TestCase):
    def test_development(self):
        for g in C.info:
            with self.subTest(generator=g):
                exercise(C, check, g)

    def test_order_and_burn(self):
        case = C.make("C01", random.Random(23), 3, 2)
        before = check("C01", case)
        case["lines"].reverse()
        self.assertEqual(certify(C, check, "C01", case)[0], {k: str(v) for k, v in before.items()})
        case["lines"] = [
            ["V0", "V1", 3000],
            ["V0", "V2", 3000],
            ["V1", "Z", 9000],
            ["V2", "Z", 6000],
            ["V0", "R", 200],
        ]
        case["fee"] = 10
        self.assertEqual(certify(C, check, "C01", case)[0]["result"], "3")
        case["lines"][0][2] = 7100
        with self.assertRaises(AssertionError):
            check("C01", case)

    def test_cutoff(self):
        case = {"epochs": [dict(rate_bps=100, stakes=dict(A=1400, B=200)) for _ in range(3)], "price": 10}
        keys, _ = certify(C, check, "C02", case)
        self.assertEqual([keys["paid" + str(i)] for i in (1, 2, 3)], ["12", "9", "7"])
        self.assertEqual(keys["result"], "2")

    def test_dilution(self):
        c = {"opening_deposit_each": 10, "target": "U", "cycles": [["U", 0, 3, 3]]}
        self.assertEqual(certify(C, check, "C03", c)[0]["result"], "3")
        c["cycles"][0][1] = 25000
        self.assertEqual(certify(C, check, "C03", c)[0]["result"], "0")

    def test_half_even_ties(self):
        c = C.make("C04", random.Random(73), 1, 2)
        for row in c["postings"]:
            row[2:] = [25, [[1, 10, "E"]]]
        self.assertEqual(certify(C, check, "C04", c)[0]["winner"], "1")
        next(r for r in c["postings"] if r[0] == c["priority"][3])[3][0][2] = "H"
        self.assertEqual(certify(C, check, "C04", c)[0]["winner"], "4")

    def test_largest_remainder_and_restriction(self):
        c = {"target": "A", "lots": [["ALPHA", k, 1, None] for k in "DCBA"]}
        self.assertEqual(certify(C, check, "C05", c)[0]["result"], "more pooled")
        c["lots"].append(["ALPHA", "C", 2, "A"])
        self.assertEqual(certify(C, check, "C05", c)[0]["pool"], "3")

    def test_expiry_and_ties(self):
        c = dict(T=10, W=4, deposits=[["A", 9, 1], ["B", 7, 3], ["C", 6, 200], ["D", 10, 100]])
        self.assertEqual(certify(C, check, "C06", c)[0]["result"], "A")
        c["deposits"][1][1] += 1
        self.assertEqual(certify(C, check, "C06", c)[0]["result"], "B")

    def test_cancelled_gap_and_epoch_boundary(self):
        c = dict(
            E=2,
            transfers=[
                ["A", "B", 4, 2, "origin"],
                ["C", "D", 1, 3, "custody"],
                ["D", "C", 1, 4, "claim"],
            ],
        )
        keys, _ = certify(C, check, "C07", c)
        self.assertEqual((keys["account"], keys["result"]), ("C", "custody"))

    def test_fork_reversal(self):
        c = C.make("C08", random.Random(14), 3, 2)
        for block in c["blocks"]:
            block[2] = 1
        self.assertEqual(certify(C, check, "C08", c)[0]["tip"], "1")
        next(b for b in c["blocks"] if b[0] == c["tips"][-1])[2] = 5
        self.assertEqual(certify(C, check, "C08", c)[0]["tip"], "4")

    def test_carry_no_double_issuance(self):
        case = dict(target="M", epochs=[["M", 3, [1] * 4], ["M", 57, [1] * 4]])
        keys, _ = certify(C, check, "C09", case)
        self.assertEqual((keys["remainder1"], keys["remainder2"], keys["result"]), ("3", "0", "5060"))

    def test_equal_rates_and_slot_effect(self):
        c = dict(
            target="M", opening_slots=[4] * 4, periods=[["M", [2] * 4, ["A", "B"]], ["M", [2] * 4, None]]
        )
        keys, _ = certify(C, check, "C10", c)
        self.assertEqual(keys["result"], "A")
        self.assertTrue(all(keys["cost" + k] == "zero" for k in "ABCD"))
        c["periods"][1][1] = [5, 5, 1, 1]
        self.assertEqual(certify(C, check, "C10", c)[0]["result"], "B")

    def test_remove_distractors(self):
        for g in C.info:
            for i in range(24):
                c = C.make(g, random.Random(f"accounting-inert-{g}-{i}"), 1 + i % 3, 2)
                before = certify(C, check, g, c)[0]["result"]
                if g == "C01":
                    c["lines"] = [r for r in c["lines"] if not r[1].startswith("N")]
                elif g == "C02":
                    for row in c["epochs"]:
                        row["stakes"] = {k: q for k, q in row["stakes"].items() if k in "AB"}
                elif g == "C03":
                    c["cycles"] = [r for r in c["cycles"] if r[0] == c["target"]]
                elif g == "C04":
                    c["postings"] = [r for r in c["postings"] if r[0] in c["priority"]]
                elif g == "C05":
                    c["lots"] = [r for r in c["lots"] if r[0] == "ALPHA"]
                elif g == "C06":
                    c["deposits"] = [r for r in c["deposits"] if r[1] < c["T"]]
                elif g == "C07":
                    c["transfers"] = [r for r in c["transfers"] if r[3] > c["E"]]
                elif g == "C08":
                    c["transactions"] = {k: row for k, row in c["transactions"].items() if row[0] == "X"}
                    for row in c["blocks"]:
                        row[3] = [k for k in row[3] if k in c["transactions"]]
                elif g == "C09":
                    c["epochs"] = [r for r in c["epochs"] if r[0] == c["target"]]
                elif g == "C10":
                    c["periods"] = [r for r in c["periods"] if r[0] == c["target"]]
                self.assertEqual(certify(C, check, g, c)[0]["result"], before)
