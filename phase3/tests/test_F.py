"""Boundary cases and irreversible token use across reversible belief updates."""

import unittest
from generators import F
from validators import F as audit


class Beliefs(unittest.TestCase):
    def agree(self, g, c, expected):
        self.assertEqual(audit.check(g, c)["result"], expected)
        self.assertEqual(next(n["answer"] for n in F.solve(g, c) if n["key"] == "result"), str(expected))

    def test_exclusion_and_priority(self):
        c = dict(
            target="rain",
            event=4,
            entries=[
                [1, "rain", 1, 3, 5, "+"],
                [2, "rain", 1, 3, 5, "+"],
                [4, "rain", 1, 4, 6, "-"],
                [5, "rain", 5, 0, 12, "-"],
            ],
        )
        self.agree("F01", c, "affirmed")
        self.assertEqual(audit.check("F01", c)["pos"], 2)
        c["entries"][2][4] = 7
        self.agree("F01", c, "negative override")
        c["event"] = 5
        self.agree("F01", c, "negative alone")
        c["event"] = 7
        self.agree("F01", c, "insufficient")

    def test_stale_across_restore(self):
        c = dict(
            target="p0",
            steps=[
                ["report", "p0", "+", "high"],
                ["save", 0],
                ["retract", "p0"],
                ["assert", "p1", "-", "u"],
                ["assert", "p2", "+", "v"],
                ["restore", 0],
                ["report", "p0", "-", "low"],
                ["assert", "p0", "-", "u"],
                ["assert", "p0", "-", "v"],
            ],
        )
        self.agree("F02", c, "positive report")
        c["steps"][-1][3] = "w"
        self.agree("F02", c, "negative")

    def test_score_cutoff(self):
        c = dict(
            cutoff=6,
            sources=[
                dict(w=2, flag=7, reports=[[1, "H2"], [6, "H1"]]),
                dict(w=2, flag=7, reports=[[3, "H2"]]),
            ],
        )
        self.agree("F03", c, "tied")
        c["sources"][1]["flag"] = 6
        self.agree("F03", c, "accepted")
        c["sources"][0]["flag"] = 6
        self.agree("F03", c, "insufficient")

    def test_withdrawn_condition(self):
        c = dict(
            target="Jade",
            cutoff=6,
            conditions={"Jade": [1, 2], "Quartz": [3, 4], "Slate": [5, 6]},
            evidence=[[1, 1, "true"], [2, 1, "withdrawn"], [3, 2, "false"], [7, 1, "true"]],
        )
        self.agree("F04", c, "eliminated")
        c["evidence"][2][2] = "true"
        self.agree("F04", c, "insufficient")

    def test_lost_grounding(self):
        c = dict(
            roots=["P", "R"], withdrawn="P", support={"Q": [], "S": [], "X": [["P"], ["Y"]], "Y": [["X"]]}
        )
        self.agree("F05", c, "X and Y")
        c["support"]["X"][0][0] = "S"
        self.agree("F05", c, "neither")

    def test_ternary_wrap_and_lost_guard(self):
        c = dict(initial={"p": 1, "q": 1}, flips=["p", "p"], inputs=[[["p"], 1], [["q"], 2]], ops=["XOR"])
        self.agree("F06", c, 0)
        c["flips"].append("q")
        self.agree("F06", c, "inactive")

    def test_superseded_and_withdrawn(self):
        c = dict(
            filings=[[1, "A", "true", "W", "true"], [2, "B", "false", "Y", "true"]],
            patches=[[3, "A", "false"], [4, "B", "withdraw"], [5, "B", "false"]],
            cutoff=5,
        )
        self.agree("F07", c, "true")
        c["cutoff"] = 3
        self.agree("F07", c, "conflict")

    def test_repeated_delivery(self):
        c = dict(
            target="gate",
            delivered=["L", "K", "L"],
            claims=[["K", "gate", 1, "keep", -2], ["L", "gate", -2, "revise", 1]],
        )
        self.agree("F08", c, "insufficient")
        c["claims"][1][4] = 2
        self.agree("F08", c, "accept")

    def test_independence_and_expiry(self):
        c = dict(
            T=8,
            window=3,
            lineage={"S1": "L1", "S2": "L1", "S3": "L2"},
            observations=[[5, "S1", "Cedar"], [7, "S2", "Cedar"], [9, "S3", "Cedar"]],
        )
        self.agree("F09", c, "neither")
        c["observations"][2][0] = 8
        self.agree("F09", c, "Cedar")
        audit.check_values("F09", c, F.solve("F09", c))

    def test_simultaneous_defeat(self):
        c = dict(
            target="gate",
            query=3,
            rows=[[1, "gate", "defeat", 2], [3, "gate", "support", 0], [4, "gate", "support", 0]],
        )
        self.agree("F10", c, "defeated")
        c["query"] = 4
        self.agree("F10", c, "reinstated")
