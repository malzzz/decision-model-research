"""Memory and revision property checks over throwaway seeds, never release IDs."""

from importlib import import_module
import json
import random
import unittest


def changed(a, b):
    """Count differing atomic values. Twins preserve the shape of the case."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(changed(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return sum(changed(x, y) for x, y in zip(a, b, strict=True))
    return int(a != b)


class MemoryProperties(unittest.TestCase):
    def review(self, model, audit, g, case):
        # Reconstruct the input from plain JSON, without access to the sampling order.
        raw = json.dumps(case, sort_keys=True)
        graph = model.solve(g, json.loads(raw))
        found = {}
        reach = {}
        for n in graph:
            k = n["key"]
            self.assertNotIn(k, found)
            self.assertTrue(n["question"].strip())
            self.assertEqual(len(set(n["options"])), 4)
            self.assertEqual(n["options"].count(n["answer"]), 1)
            found[k] = n["answer"]
            reach[k] = set(n["parents"])
            for p in n["parents"]:
                self.assertIn(p, reach)
                self.assertNotEqual(p, k)
                reach[k].update(reach[p])
        self.assertEqual(reach["topic"], set())
        self.assertEqual(reach["result"], found.keys() - {"topic", "result"})
        self.assertEqual(found, {k: str(v) for k, v in audit.check(g, json.loads(raw)).items()})
        if hasattr(audit, "check_values"):
            audit.check_values(g, json.loads(raw), graph)
        return found["result"], [(n["key"], n["question"], n["options"], n["parents"]) for n in graph]

    def test_agreement_and_intervention(self):
        for family in "EF":
            model = import_module(f"generators.{family}")
            audit = import_module(f"validators.{family}")
            for g in model.info:
                outcomes = set()
                flips = 0
                for i in range(180):
                    with self.subTest(g=g, i=i):
                        params = (1 + i % 3, (i // 3) % 3)
                        seed = f"property-{g}-{i}"
                        case = model.make(g, random.Random(seed), *params)
                        original, schema = self.review(model, audit, g, case)
                        outcomes.add(original)
                        twin = model.mutate(g, case)
                        self.assertEqual(case, model.make(g, random.Random(seed), *params))
                        if twin is not None:
                            self.assertEqual(changed(case, twin), 1)
                            alternate, same_schema = self.review(model, audit, g, twin)
                            self.assertNotEqual(original, alternate)
                            self.assertEqual(schema, same_schema)
                            self.assertEqual(model.paraphrase(g, case), model.paraphrase(g, twin))
                            flips += 1
                self.assertGreater(flips, 0, g)
                self.assertEqual(len(outcomes), 4, g)
