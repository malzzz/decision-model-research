"""Reference-panel tests. Uses no held-out model outcomes or inference."""

from collections import Counter
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bf_panel import (
    FLOOR,
    FROZEN,
    ROOT,
    SOLO,
    SPLITS,
    features,
    nll,
    random_panel,
    select_tail,
    smoke_panel,
    validate_p,
    winner,
)
from bf_reference import validated_work
from bf_analysis import compare_inputs, field_row, js, stratified_means, transitions, effect_summary


class PanelTests(unittest.TestCase):
    def test_draw(self):
        panel = random_panel()
        self.assertEqual(panel, json.loads(FROZEN.read_text()))
        self.assertEqual(len({x["id"] for x in panel}), 24)
        self.assertEqual(
            Counter((x["family"], x["split"]) for x in panel),
            {(f, s): 2 for f in "ABCDEF" for s in SPLITS},
        )
        jobs = list(validated_work(panel, SPLITS))
        self.assertEqual(len(jobs), 120)
        for _, req in jobs:
            self.assertEqual(list(req), ["state", "questions"])

    def test_diagnostic_categories(self):
        d = {f"{j:02}": dict(gain=j - 10, movement=j + 1, reversal=0, length=900 + j) for j in range(20)}
        d["19"]["reversal"] = 0.9
        d["02"]["reversal"] = 0.89
        excluded = {"01"}
        selected = select_tail(d, excluded)
        self.assertEqual(len(selected), 9)
        self.assertNotIn("01", selected)
        self.assertEqual(selected["19"], ("high_confidence_reversal", 0.9))
        self.assertEqual(selected["18"], ("improvement", 8))
        self.assertEqual(selected["02"], ("regression", -8))
        self.assertEqual(selected["03"], ("stable", 4))
        self.assertEqual(selected["16"], ("long", 916))
        self.assertEqual(select_tail(dict(reversed(list(d.items()))), excluded), selected)

    def test_scores(self):
        a, b = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
        row = field_row(a, b, "A")
        self.assertEqual(row["agree"], 0)
        self.assertEqual(row["brier_bf16"], 2.0)
        self.assertAlmostEqual(js(a, b), math.log(2.0))
        self.assertEqual(nll(b, "A"), -math.log(FLOOR))
        self.assertEqual(winner([0.25] * 4), "A")
        for v in ([float("nan")] * 4, [0.0, 0.0, 0.0, 0.85], [0.0, 0.0, 1.0, 0.0, 0.0]):
            with self.assertRaises(AssertionError):
                validate_p(v)

    def test_aggregation(self):
        groups = [(split, "A") for split in SPLITS for _ in range(2)]
        vals = np.array([[1.0, 2.0], [1.0, 2.0], [4.0, 8.0], [4.0, 8.0]])
        means, draws = stratified_means(vals, groups, np.random.default_rng(1))
        np.testing.assert_allclose(means, [2.0, 4.0])
        np.testing.assert_allclose(draws[0], [2.0, 4.0])

    def test_solo_and_two_orders(self):
        best, poor = [0.94, 0.02, 0.02, 0.02], [0.08, 0.88, 0.02, 0.02]
        points = {
            SOLO: poor,
            "S1.common.first": best,
            "S5.common.first": poor,
            "S1.common.last": poor,
            "S5.common.last": poor,
        }
        v = features({name: dict(p=ps, gold="A", tokens=32) for name, ps in points.items()})
        self.assertEqual(v["reversal"], 0.94)
        self.assertAlmostEqual(v["gain"], math.log(0.94 / 0.08) / 2)
        rows = [
            dict(
                id="1",
                family="A",
                split=SPLITS[0],
                reason="stable",
                panel="selected",
                generator="A01",
                wire="x",
                variant=name,
                **field_row(p, p, "A"),
            )
            for name, p in points.items()
        ]
        es = [row for row in transitions(rows) if row["contrast"] == "S1c-S5c"]
        result = effect_summary(es, np.random.default_rng(1))
        self.assertEqual(result["same_sign"], 1)
        self.assertAlmostEqual(result["mean_nll_q8"], v["gain"])
        self.assertEqual(result["same_correctness_change"], 1)

    def test_dev_smoke_and_input_mismatch(self):
        source = ROOT / "preflight/bf_smoke.jsonl"
        rec = json.loads(source.read_text())
        self.assertEqual(rec["variant"], "S1.common.last")
        self.assertEqual(rec["reason"], "smoke")
        dummy = {"p": [0.25] * 4, "gold": "B"}
        data = {rec["id"]: {rec["variant"]: dict(**dummy, body=rec["body"], aux=[dict(dummy, wire="y")])}}
        panel = smoke_panel()
        with TemporaryDirectory() as tmp:
            with gzip.open(Path(tmp) / "check.jsonl.gz", "wt") as f:
                print(
                    json.dumps(
                        dict(
                            body=rec["body"],
                            input_sha=rec["token_sha256"],
                            token_hash=rec["token_hash"],
                            tokens=rec["tokens"],
                        )
                    ),
                    file=f,
                )
            self.assertEqual(len(compare_inputs(panel, data, source, Path(tmp))), 2)
            changed = deepcopy(panel)
            changed[0]["requests"][0]["tokens"] -= 1
            with self.assertRaises(AssertionError):
                compare_inputs(changed, data, source, Path(tmp))


if __name__ == "__main__":
    unittest.main()
