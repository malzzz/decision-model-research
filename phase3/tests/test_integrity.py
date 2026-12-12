"""Ensure randomized primaries and counterfactuals keep their intended sampling units."""

from collections import Counter
import json
from pathlib import Path
from unittest import TestCase

from build import jobs, sha


class Schedule(TestCase):
    def test_separation_and_counterbalancing(self):
        dev = json.loads(Path("design/splits.json").read_text())["development"]
        seen = set()
        tally = Counter()
        for f in "ABCDEF":
            for i in range(1, 11):
                g = f + f"{i:02}"
                split = ["development", "new_instances"] if i < 9 else ["new_structures"]
                positions = Counter()
                for s in split:
                    # Dry-run salt even if the release salt is available.
                    batch = list(jobs(g, s, dev if s == "development" else "throwaway/" + s))
                    self.assertEqual(
                        {(l, n) for _, l, n, _ in batch}, {(l, n) for l in [1, 2, 3] for n in [0, 1, 2]}
                    )
                    for seed, level, noise, slot in batch:
                        self.assertNotIn(seed, seen)
                        seen.add(seed)
                        positions[slot] += 1
                        tally[s] += 1
                self.assertEqual(positions, Counter({0: 5, 1: 5, 2: 5, 3: 5}))
        self.assertEqual(tally, {"development": 480, "new_instances": 480, "new_structures": 240})

    def test_release_commitment_if_published(self):
        file = Path("manifests/confirmatory-salt.txt")
        if file.is_file():
            self.assertEqual(
                sha(file.read_text().strip()),
                json.loads(Path("design/splits.json").read_text())["commitment"],
            )
