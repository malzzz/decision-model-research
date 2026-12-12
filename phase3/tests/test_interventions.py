"""Exercise every intervention on independent throwaway inputs without a model."""

from collections import Counter
from importlib import import_module
import os
import unittest

from adapters import systemone
from audit import verify
from build import generate, design_hash
from schemas.encoding import Encoder


@unittest.skipUnless(os.getenv("CLEF_ENCODER"), "export CLEF_ENCODER for integration checks")
class Experiments(unittest.TestCase):
    def test_three_levels_per_design(self):
        enc = Encoder(os.environ["CLEF_ENCODER"])
        for family in "ABCDEF":
            for g in import_module("generators." + family).info:
                with self.subTest(generator=g):
                    count = 0
                    levels = set()
                    checked = Counter()
                    for r in generate(g, "development", "integration-only-seed", enc, design_hash(g)):
                        verify(r)
                        if r["kind"] == "primary":
                            count += 1
                            levels.add(r["level"])
                        for v in r["schemas"]:
                            checked[v["condition"]] += 1
                            self.assertLessEqual(v["encoded"]["total"], 16384)
                            if v["condition"] == "S9":
                                self.assertEqual(v["delta_tokens"], 0)
                                self.assertTrue(v["spans_equal"])
                            if "aligned_to" in v:
                                # Any mismatch is explicitly encoded. Do not discard the observation.
                                self.assertEqual(
                                    v["same_anchor"], v["position"] == "first" or v["offset_tokens"] == 0
                                )
                                base = systemone(r, v["condition"] + "." + v["position"])
                                aligned = systemone(r, v)
                                self.assertEqual(base["state"], aligned["state"])
                                self.assertEqual(base["questions"]["x"], aligned["questions"]["x"])
                                y = base["questions"]["y"]
                                self.assertEqual(
                                    y["instructions"] + v["auxiliary_suffix"],
                                    aligned["questions"]["y"]["instructions"],
                                )
                                self.assertEqual(y["criteria"], aligned["questions"]["y"]["criteria"])
                        if count == 3:
                            break
                    self.assertEqual(levels, {1, 2, 3})
                    self.assertTrue(all(checked[k] for k in ["S0", "S4", "S5", "S8", "S9"]))
