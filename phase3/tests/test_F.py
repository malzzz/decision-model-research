"""Boundary cases and irreversible token use across reversible belief updates."""
import unittest
from generators import F
from validators import F as audit


class Beliefs(unittest.TestCase):
    def agree(self, g, c, expected):
        self.assertEqual(audit.check(g, c)["result"], expected)
        self.assertEqual(next(n["answer"] for n in F.solve(g, c) if n["key"] == "result"), expected)

    def test_exclusion_and_priority(self):
        c = dict(target="rain", event=4, entries=[
            [1, "rain", 1, 3, 5, "+"], [2, "rain", 1, 3, 5, "+"],
            [4, "rain", 1, 4, 6, "-"], [5, "rain", 5, 0, 12, "-"]])
        self.agree("F01", c, "affirmed")
        self.assertEqual(audit.check("F01", c)["pos"], 2)
        c["entries"][2][4] = 7
        self.agree("F01", c, "negative override")
        c["event"] = 5
        self.agree("F01", c, "negative alone")
        c["event"] = 7
        self.agree("F01", c, "insufficient")

    def test_stale_across_restore(self):
        c = dict(target="p0", steps=[
            ["report", "p0", "+", "high"], ["save", 0], ["retract", "p0"],
            ["assert", "p1", "-", "u"], ["assert", "p2", "+", "v"], ["restore", 0],
            ["report", "p0", "-", "low"], ["assert", "p0", "-", "u"], ["assert", "p0", "-", "v"]])
        self.agree("F02", c, "positive report")
        c["steps"][-1][3] = "w"
        self.agree("F02", c, "negative")
