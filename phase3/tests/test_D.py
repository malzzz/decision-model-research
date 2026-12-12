"""Semantic attribution checks for the synthetic execution rules."""

import json
import random
import re
import unittest

from generators import D
from validators.D import check
from validators.ledger_checks import certify, exercise


class Semantics(unittest.TestCase):
    def test_development(self):
        for g in D.info:
            with self.subTest(generator=g):
                exercise(D, check, g)

    def test_independent_relabelling(self):
        for g in D.info:
            for i in range(36):
                rng = random.Random(f"semantic-rename-{g}-{i}")
                original = D.make(g, rng, i % 3 + 1, i // 3 % 3)
                body = json.dumps(original)
                ids = sorted(set(re.findall(r"0x[0-9a-f]{4}", body)))
                self.assertGreaterEqual(len(ids), 2)
                fresh = ["0x%04x" % v for v in rng.sample(range(65536), len(ids))]
                names = dict(zip(ids, fresh))
                changed = json.loads(re.sub(r"0x[0-9a-f]{4}", lambda m: names[m[0]], body))
                self.assertEqual(certify(D, check, g, original), certify(D, check, g, changed))

    def test_zero_and_priority(self):
        c = D.make("D01", random.Random(72), 1, 0)
        a, b, _ = c["participants"]
        s, t = c["collector"], c["focus"]
        rows = [[a, b, t, 5], [b, a, t, 5], [a, s, t, 5], [s, a, t, 5]]
        c["frames"][0]["leaves"] = rows
        self.assertEqual(certify(D, check, "D01", c)[0]["result"], "rebalance")
        rows[2][3] += 1
        self.assertEqual(certify(D, check, "D01", c)[0]["result"], "fee-bearing")

    def test_reserve_signs(self):
        c = D.make("D02", random.Random(48), 2, 0)
        x, y = c["pool_assets"]
        for a, b, expected in [
            (0, 0, "transfer"),
            (1, -1, "swap"),
            (-1, 0, "withdrawal"),
            (1, 2, "deposit"),
        ]:
            c["log"] = [["u", x, 4], ["v", x, -4 - a], ["u", y, 6], ["v", y, -6 - b]]
            self.assertEqual(certify(D, check, "D02", c)[0]["result"], expected)

    def test_cutoff_and_same_tick(self):
        c = D.make("D03", random.Random(12), 1, 0)
        x = c["actors"][0]
        c.update(
            T=8,
            deadline=8,
            quorum=1,
            events=[[8, x, c["signal_code"], 1], [9, x, c["attest_codes"][0], 2]],
        )
        self.assertEqual(certify(D, check, "D03", c)[0]["result"], "awaiting")
        c["events"][1][0] = 8
        self.assertEqual(certify(D, check, "D03", c)[0]["result"], "finalized")
        c["events"][0][0] = 5
        self.assertEqual(certify(D, check, "D03", c)[0]["result"], "escalated")

    def test_trace_tie(self):
        c = D.make("D04", random.Random(19), 3, 2)
        for _, _, rs in c["frames"]:
            for row in rs:
                row[1:] = ["outsider1", "outsider2"]
        c["references"] = [
            ["funding", "RIR"],
            ["distribution", "ISS"],
            ["rebalance", "SRI"],
            ["transit", "RSX"],
        ]
        self.assertEqual(certify(D, check, "D04", c)[0]["result"], "transit")
        for _, _, rs in c["frames"]:
            for row in rs:
                row[1:] = c["controlled"]
        c["frames"].reverse()
        self.assertEqual(certify(D, check, "D04", c)[0]["result"], "funding")

    def test_ignore_sibling_escrow(self):
        c = dict(
            sink="y", frames=[["x", None, 1, "L", "L"], ["y", "x", 0, "L", "E"], ["z", "x", 1, "L", "E"]]
        )
        self.assertEqual(certify(D, check, "D05", c)[0]["result"], "settle")
        c["sink"] = "z"
        self.assertEqual(certify(D, check, "D05", c)[0]["result"], "stake")

    def test_schedule_priority_and_zero(self):
        c = dict(
            target="x",
            assets=["a", "b"],
            opening=[1, 3],
            frames=[["x", 0, [[1, "a"], [2, "a"], [3, "b"], [4, "b"]]]],
        )
        self.assertEqual(certify(D, check, "D06", c)[0]["result"], "insufficient")
        c["frames"][0][1] = 1
        self.assertEqual(certify(D, check, "D06", c)[0]["result"], "order failure")
        c["frames"][0][1] = 0
        c["opening"] = [2, 2]
        self.assertEqual(certify(D, check, "D06", c)[0]["result"], "round trip")

    def test_opposite_differences(self):
        c = D.make("D07", random.Random(4), 1, 2)
        for row in c["rows"]:
            row[5] = 1 + int((row[1] == c["kinds"]["transfer"]) == (row[2] == c["assets"][0]))
        self.assertEqual(certify(D, check, "D07", c)[0]["result"], "both")

    def test_mirror_multiplicity(self):
        c = D.make("D08", random.Random(24), 1, 0)
        a = c["partners"][0]
        x, y = c["pairs"][0]
        c["reports"] = [[a, x, 2], [a, x, 2], [a, y, -3]]
        c["ledger"] = [[a, x, -2], [a, x, 3], [a, y, -2]]
        self.assertEqual(certify(D, check, "D08", c)[0]["complete1"], "1")
        c["ledger"][1][2] = -2
        self.assertEqual(certify(D, check, "D08", c)[0]["complete1"], "0")

    def test_remove_distractors(self):
        for g in D.info:
            for i in range(24):
                c = D.make(g, random.Random(f"semantic-inert-{g}-{i}"), 1 + i % 3, 2)
                before = certify(D, check, g, c)[0]["result"]
                if g == "D01":
                    for frame in c["frames"]:
                        frame["leaves"] = [r for r in frame["leaves"] if r[2] == c["focus"]]
                elif g == "D02":
                    c["log"] = [r for r in c["log"] if r[1] in c["pool_assets"]]
                elif g == "D03":
                    c["events"] = [
                        r for r in c["events"] if r[2] in c["attest_codes"] + [c["signal_code"]]
                    ]
                elif g == "D04":
                    root = next(k for k, p, _ in c["frames"] if p is None)
                    c["frames"] = [r for r in c["frames"] if r[1] != root or r[0] == c["target"]]
                elif g == "D05":
                    keep = {c["sink"]}
                    while True:
                        larger = keep | {r[1] for r in c["frames"] if r[0] in keep}
                        if larger == keep:
                            break
                        keep = larger
                    c["frames"] = [r for r in c["frames"] if r[0] in keep]
                elif g == "D06":
                    c["frames"] = [r for r in c["frames"] if r[0] == c["target"]]
                elif g == "D07":
                    c["rows"] = [r for r in c["rows"] if r[0][0] == c["target"][0]]
                elif g == "D08":
                    c["ledger"] = [r for r in c["ledger"] if abs(r[2]) <= 4]
                elif g == "D09":
                    c["events"] = [r for r in c["events"] if r[0] == c["target"]]
                elif g == "D10":
                    c["rows"] = [r for r in c["rows"] if (r[0], r[1]) == (c["vault"], c["actor"])]
                self.assertEqual(certify(D, check, g, c)[0]["result"], before)

    def test_inactive_holder_not_custody(self):
        c = dict(accounts=["w", "x", "y", "z"], target="M", events=[["M", "x", 1], ["M", "w", -1]])
        self.assertEqual(certify(D, check, "D09", c)[0]["result"], "transfer")
        c["events"][1][1] = "x"
        self.assertEqual(certify(D, check, "D09", c)[0]["result"], "custody")

    def test_ambiguous_receipt_rejected(self):
        c = dict(vault="v", actor="a", rate_pct=100, opening=25, closing=25, rows=[["v", "a", 6]])
        with self.assertRaises(ValueError):
            check("D10", c)
