"""Statistical invariants on artificial probabilities. No model or corpus access."""

import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import effects as e


def fake(i, b2=True):
    """Artificial, analytic four-way fixtures with one gold move and one regression."""
    a, b, c, d = [0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.25] * 4
    cells = {
        "S0.solo": d,
        "S1.common.first": a,
        "S1.common.last": b,
        "S5.common.first": b,
        "S5.common.last": c,
        "S3.first": a,
        "S3.last": b,
        "S6.first": a,
        "S6.last": b,
        "S7.first": a,
        "S7.last": b,
        "S2.common.first": c,
        "S2.common.last": c,
    }
    for v, p in cells.items():
        yield dict(
            id=str(i),
            cluster=str(i),
            kind="primary",
            gold="A",
            family="A",
            generator=f"A{i % 2:02}",
            level=1,
            noise=0,
            depth=2,
            state_tokens=3,
            tokens=100,
            n_direct=1,
            n_intermediate=2,
            branching=False,
            split="development",
            variant=v,
            body=json.dumps(p),
            p=p,
            distance=2 if v.startswith("S2.") else None,
            b2=b2,
        )


class Tests(unittest.TestCase):
    def read(self, rows):
        with TemporaryDirectory() as td:
            f = Path(td) / "fixtures.jsonl.gz"
            with gzip.open(f, "wt") as g:
                for r in rows:
                    g.write(json.dumps(r) + "\n")
            return e.load(f, "pilot")

    def test_brier_nll_and_zero(self):
        p = np.array([[[0.25] * 4], [[0, 1, 0, 0]], [[1, 0, 0, 0]]])
        s = e.score(p, np.array([0, 0, 0]))
        np.testing.assert_allclose(s["brier"][:, 0], [0.75, 2, 0])
        np.testing.assert_allclose(s["nll"][:, 0], [math.log(4), -math.log(e.EPS), 0])
        np.testing.assert_allclose(e.js(p, p), 0)
        np.testing.assert_allclose(e.js(p[1], p[2]), math.log(2))

    def test_exact_transitions(self):
        self.assertEqual(e.mcnemar(0, 0), 1.0)
        self.assertEqual(e.mcnemar(0, 4), 0.125)
        self.assertEqual(e.mcnemar(4, 1), 0.375)
        self.assertEqual(e.mcnemar(600, 600), 1.0)

    def test_calibration_and_complete_ties(self):
        bins, r, ece, aurc = e.calibration(np.array([0.4, 0.9, 0.4, 1.0]), np.array([1.0, 1.0, 0.0, 1.0]))
        self.assertEqual([b["n"] for b in bins], [0, 0, 0, 0, 2, 0, 0, 0, 0, 2])
        self.assertEqual([x["n"] for x in r], [1, 2, 4])
        self.assertAlmostEqual(ece, 0.075)
        self.assertAlmostEqual(aurc, 0.125)

    def test_bootstrap_strata(self):
        meta = [
            dict(id=str(i), generator=g, split=s, family=f)
            for i, (s, f, g) in enumerate(
                [("a", "A", "G"), ("a", "A", "H"), ("a", "A", "H"), ("a", "B", "J"), ("b", "A", "K")]
            )
        ]
        for mode in (False, True):
            w = np.concatenate(list(e.weights(meta, 510, mode)))
            self.assertEqual(w.shape, (510, 5))
            np.testing.assert_allclose(w.sum(axis=1), 1)
            np.testing.assert_allclose(w[:, :3].sum(axis=1), 0.6)
            np.testing.assert_allclose(w[:, 3:], 0.2)
            self.assertGreater(w[:, 1].var(), 0)
            self.assertTrue(np.array_equal(w, np.concatenate(list(e.weights(meta, 510, mode)))))

    def test_marginalization_and_aliases(self):
        data = self.read([*fake(0), *fake(1, False)])
        result = e.analyze(data, draws=120)
        tab = {(r["contrast"], r["position"]): r for r in result["contrasts"]}
        d = tab[e.PRIMARY, "average"]
        self.assertEqual(d["n"], 2)
        self.assertEqual(d["corrections"], 2)
        self.assertEqual(d["regressions"], 0)
        self.assertEqual(d["wrong_switch"], 2)
        self.assertAlmostEqual(d["delta_nll"], 0.5 * math.log(7))
        self.assertAlmostEqual(d["delta_accuracy"], 0.5)
        self.assertAlmostEqual(d["last_minus_first"], -math.log(7))
        self.assertAlmostEqual(d["nll_hier_lo"], d["nll_hier_hi"])
        self.assertAlmostEqual(tab["S1c-S0", "average"]["delta_nll"], math.log(4) + 0.5 * math.log(0.07))
        self.assertEqual(tab["S1c-S2c", "average"]["n"], 1)
        self.assertEqual(tab["S6-S7", "average"]["n"], 1)
        self.assertEqual(tab["S6-S7", "average"]["delta_nll"], 0)
        self.assertEqual(tab["S1c-S0", "last"]["regressions"], 2)
        self.assertNotIn("accuracy_exact_p", d)

    def test_invalid_data(self):
        for override in (
            dict(p=[0.12] * 4),
            dict(split="new_instances"),
            dict(gold="B"),
            dict(p=[0.2, -0.1, 0.4, 0.5]),
            dict(p=[float("nan")] * 4),
        ):
            rows = list(fake(0))
            rows[1].update(override)
            with self.assertRaises((AssertionError, ValueError)):
                self.read(rows)
        with self.assertRaises(AssertionError):
            self.read([*fake(0), *fake(0)])

    def test_optional_alias_without_second_position(self):
        rows = list(fake(0, b2=False))
        rows = [r for r in rows if r["variant"] != "S6.last"]
        data = self.read(rows)
        self.assertNotIn("S6.first", data[0]["cells"])

    def test_eligible_distance_and_bonferroni(self):
        # B2 filters the distance comparison. The full B1 set retains the
        # structural annotation regardless of which graph probes were measured.
        rows = [*fake(0), *fake(1, False)]
        for r in rows:
            r["far_distance"] = 2
        data = self.read(rows)
        for d in data:
            d["meta"]["split"] = "new_instances"
        result = e.analyze(data, draws=150)
        tab = {
            r["contrast"]: r
            for r in result["contrasts"]
            if r["sample"] == e.POOL and r["position"] == "average"
        }
        self.assertEqual(tab[e.PRIMARY]["role"], "primary")
        self.assertEqual(tab["S1c-S2c"]["role"], "secondary")
        self.assertNotIn("bonf_lo", tab[e.PRIMARY])
        self.assertLessEqual(tab["S1c-S2c"]["bonf_lo"], tab["S1c-S2c"]["nll_hier_lo"])
        grouped = {
            r["factor"]: r["n"]
            for r in result["subgroups"]
            if r["sample"] == e.POOL and r["contrast"] == e.PRIMARY and r["level"] == "2"
        }
        self.assertEqual(grouped["far_distance"], 2)
        self.assertEqual(grouped["b2_far_distance"], 1)

    def test_paired_order_loss_precedes_average(self):
        rows = list(fake(0))
        rows[1]["p"] = [0.0, 1.0, 0.0, 0.0]
        rows[1]["body"] = "new"
        result = e.analyze(self.read(rows), draws=10)
        d = next(
            r for r in result["contrasts"] if r["contrast"] == e.PRIMARY and r["position"] == "average"
        )
        self.assertAlmostEqual(d["test_nll"], -0.5 * (math.log(0.1) + math.log(e.EPS)))
        self.assertAlmostEqual(d["delta_nll_floor_1em8"], 0.5 * math.log(1e-8 / 0.1))
        self.assertLess(d["delta_nll_floor_1em15"], d["delta_nll"])

    def test_heterogeneous_effects(self):
        # Two distinct observations are resampled at fixed positions as one unit each.
        rows = []
        for i in range(12):
            for r in fake(i):
                if i % 2 == 1 and r["variant"].startswith("S1."):
                    r.update(p=[0.01, 0.33, 0.33, 0.33], body="replacement")
                rows.append(r)
        result = e.analyze(self.read(rows), draws=120)
        key = next(
            r for r in result["contrasts"] if r["contrast"] == e.PRIMARY and r["position"] == "average"
        )
        self.assertAlmostEqual(key["delta_nll"], 0.25 * math.log(7) + 0.5 * math.log(0.1))
        self.assertGreater(
            key["nll_hier_hi"] - key["nll_hier_lo"], key["nll_fixed_hi"] - key["nll_fixed_lo"]
        )


if __name__ == "__main__":
    unittest.main()
