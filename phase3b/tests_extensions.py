"""B3–B5 synthetic unit and end-to-end checks. No inference and no held-out corpus."""

import copy
import math
import unittest

import numpy as np

import extensions as ex


def score(i, schema, order, kind="primary", p=(0.8, 0.1, 0.05, 0.05), gold="A", aux="A"):
    c = str(i)
    variant = f"{schema}.common.{order}" if schema != "S0" else "S0.solo"
    return dict(
        cluster=c,
        id=c if kind == "primary" else f"{c}-{kind}",
        kind=kind,
        split="development",
        generator="A01",
        family="A",
        level=1,
        depth=3,
        noise=2,
        body="fixture",
        tokens=250,
        variant=variant,
        p=p,
        gold=gold,
        aux=[]
        if schema == "S0"
        else [dict(p=(0.85, 0.05, 0.05, 0.05), gold=aux, k=schema, relation="test", distance=1)],
    )


def cases():
    records = []
    keys = {}
    for i in range(8):
        for kind in ("primary", "counterfactual", "naming"):
            cf = kind == "counterfactual"
            for s, o in ex.VARIANTS.values():
                if s == "S2" and i < 4:
                    continue
                if s in ("S2", "S4") and kind == "naming":
                    continue
                aux = "B" if cf and s == "S1" and i % 2 else "A"
                update = cf and s == "S1" and o == "last" and i % 2
                p = [0.02, 0.90, 0.05, 0.03] if update else [0.9, 0.05, 0.03, 0.02]
                row = score(i, s, o, kind, p, "B" if cf else "A", aux)
                keys[row["id"]] = (tuple("ABCD"), row["gold"], {"s1": "B" if cf and i % 2 else "A"})
                records.append(row)
    return records, keys


class Scoring(unittest.TestCase):
    def test_movement(self):
        a = score(1, "S1", "last", p=[1, 0, 0, 0])
        b = score(1, "S1", "last", "counterfactual", [0, 1, 0, 0], "B")
        m = ex.pair_detail(a, b, True)
        self.assertEqual(m["directed"], 1)
        self.assertEqual(m["margin_shift"], 2)
        self.assertEqual(m["both_correct"], 1)
        self.assertEqual(m["same_top"], 0)
        self.assertAlmostEqual(m["jsd"], math.log(2))
        self.assertAlmostEqual(m["pair_nll"], 0)
        self.assertEqual(m["max_abs"], 1)
        b["p"] = [1, 0, 0, 0]
        m = ex.pair_detail(a, b, True)
        self.assertEqual(m["same_top"], 1)
        self.assertEqual(m["stuck_correct"], 1)
        self.assertEqual(m["directed"], 0)
        self.assertAlmostEqual(m["change_nll"], -math.log(1e-12))

    def test_strict_direction_vs_margin(self):
        a = score(1, "S0", "solo", p=[0.25] * 4)
        b = score(1, "S0", "solo", "counterfactual", [0.3, 0.44, 0.2, 0.06], "B")
        r = ex.pair_detail(a, b, True)
        self.assertEqual(r["new_over_old"], 1)
        self.assertEqual(r["directed"], 0)
        self.assertEqual(r["original_prediction"], "A")
        b["p"] = [0.25] * 3 + [float("nan")]
        with self.assertRaises(AssertionError):
            ex.pair_detail(a, b, True)

    def test_invariance_and_hc(self):
        a = score(1, "S5", "first", p=[0.45, 0.3, 0.2, 0.05])
        b = score(1, "S5", "first", "naming", [0, 0.9, 0.04, 0.06])
        b["aux"][0]["p"] = [0.03, 0.01, 0.95, 0.01]
        s = ex.pair_detail(a, b, False)
        self.assertEqual(s["hc_disagreement"], 1)
        self.assertEqual(s["auxiliary_flip"], 1)
        self.assertEqual(s["change_correct"], -1)
        self.assertGreater(s["change_brier"], 0)
        b["aux"][0]["gold"] = "B"
        with self.assertRaises(AssertionError):
            ex.pair_detail(a, b, False)

    def test_two_orders_are_one_unit(self):
        records, keys = cases()
        panels = ex.details(ex.index_rows(records), keys)
        rows = ex.average_orders(panels["counterfactual"])
        self.assertEqual(sum(r["schema"] == "S2" for r in rows), 4)
        self.assertEqual(sum(r["schema"] == "S1" for r in rows), 8)
        s1 = next(r for r in rows if r["schema"] == "S1" and r["cluster"] == "1")
        self.assertEqual(s1["same_top"], 0.5)
        self.assertEqual(s1["both_correct"], 0.5)
        self.assertEqual(s1["directed_delta_vs_S5"], 0.5)
        self.assertAlmostEqual(s1["pair_nll_reduction_vs_S5"], math.log(0.90 / 0.05) / 4)
        _, est = ex.pair_tables(panels["counterfactual"], "counterfactual", 200)
        interaction = next(
            r
            for r in est
            if r["schema"] == "S1"
            and r["subgroup"] == "immediate_interaction"
            and r["metric"] == "directed_delta_vs_S5"
        )
        self.assertEqual(interaction["clusters"], 8)
        self.assertEqual(interaction["mean"], 0.5)
        self.assertAlmostEqual(interaction["obs_lo"], 0.5)
        summary, est = ex.pair_tables(panels["naming"], "naming", 200)
        self.assertTrue(all(r["same_top"] == 1 for r in summary))
        self.assertTrue(all(r["mean"] == 0 for r in est if r["metric"] == "effect_change_vs_S5"))

    def test_reject_duplicates_and_missing_position(self):
        records, keys = cases()
        with self.assertRaises(AssertionError):
            ex.index_rows(records + records[:1])
        idx = ex.index_rows(records)
        del idx["1"]["counterfactual"]["S5", "last"]
        panel = ex.details(idx, keys)
        self.assertNotIn("1", {r["cluster"] for r in panel["counterfactual"]})
        self.assertIn("1", {r["cluster"] for r in panel["naming"]})

    def test_quadrants_include_ties(self):
        records, keys = cases()
        aux = ex.details(ex.index_rows(records), keys)["auxiliary"]
        counts, _ = ex.aux_tables(aux)
        s = next(
            x
            for x in counts
            if x["order"] == "combined" and x["schema"] == "S1" and x["baseline"] == "solo"
        )
        self.assertEqual(s["clusters"], 8)
        self.assertEqual(s["tied"], 16)
        self.assertEqual(s["degraded"], 0)
        self.assertEqual(s["improved"], 0)


class Inference(unittest.TestCase):
    def test_weights_keep_strata(self):
        records = [
            dict(split="x" if i < 5 else "y", family="A" if i < 8 else "B", generator=i // 3, cluster=i)
            for i in range(12)
        ]
        for hier in (False, True):
            w = ex.bootstrap_weights(records, 200, hier, "check")
            self.assertTrue(np.allclose(w.sum(1), 1))
            self.assertTrue(np.allclose(w[:, :5].sum(1), 5 / 12))
            self.assertTrue(np.allclose(w[:, 5:8].sum(1), 3 / 12))
            self.assertTrue(np.allclose(w[:, 8:].sum(1), 4 / 12))
            self.assertTrue(np.array_equal(w, ex.bootstrap_weights(records, 200, hier, "check")))

    def test_generator_adjustment_and_pair_difference(self):
        rows = []
        for i in range(60):
            for order in ex.ORDERS:
                y = i % 2
                p = 0.1 + (i % 7) * 0.10
                nll = -math.log(p)
                outcome = 0.25 * y + 10 * (i // 20) + 0.1 * p - 0.2 * nll + int(order == "last")
                rows.append(
                    dict(
                        cluster=i,
                        generator=f"A{i // 20}",
                        order=order,
                        split="development",
                        level=i % 3,
                        noise=(i // 3) % 3,
                        p_solo=p,
                        nll_solo=nll,
                        correct_aux=y,
                        outcome=outcome,
                    )
                )
        fit = ex.regress(rows, "correct_aux", ["outcome"])[0]
        self.assertAlmostEqual(fit["slope"], 0.25)
        self.assertEqual(fit["orders"], 120)
        self.assertEqual(fit["clusters"], 60)
        self.assertEqual(fit["generators"], 3)
        paired = ex.regress(rows, "correct_aux", ["outcome"], comparator=rows)[0]
        self.assertAlmostEqual(paired["slope"], 0)
        self.assertAlmostEqual(paired["obs_se"], 0)
        other = copy.deepcopy(rows)
        for r in other:
            r["outcome"] += 0.13 * r["correct_aux"]
        self.assertAlmostEqual(ex.regress(rows, "correct_aux", ["outcome"], other)[0]["slope"], -0.13)
        for r in rows:
            r["correct_aux"] = 1
        self.assertIsNone(ex.regress(rows, "correct_aux", ["outcome"])[0]["slope"])

    def test_partition_labels(self):
        merged = list(ex.cohorts([dict(split=x) for x in ex.SPLITS]))
        self.assertEqual(len(merged), 4)
        self.assertEqual({r["split"] for r in merged[-1][1]}, {"new_instances", "new_structures"})
        self.assertEqual(len(list(ex.cohorts([dict(split="development")]))), 1)


if __name__ == "__main__":
    unittest.main()
