"""Replay the captured GPU routes on CPU and independently check the accounting."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import unittest

from moe_metal import PLANS, SAMPLES, summarize

DATA = Path(__file__).resolve().parents[1] / "notes/2026-12-22-moe"


class MoeTest(unittest.TestCase):
    def test_trace_matches_measurements(self):
        traces = defaultdict(list)
        with gzip.open(DATA / "paired.jsonl.gz", "rt") as stream:
            for line in stream:
                item = json.loads(line)
                key = item["seed"], item["rows"], item["routing"]
                self.assertEqual(item["layer"], len(traces[key]))
                self.assertEqual(len(item["ids"]), item["rows"])
                counts = Counter()
                for ids, weights in zip(item["ids"], item["weights"], strict=True):
                    self.assertEqual(len(ids), 8)
                    self.assertEqual(len(set(ids)), 8)
                    self.assertTrue(all(0 <= e < 256 for e in ids))
                    self.assertEqual(len(weights), 8)
                    self.assertTrue(all(w > 0 for w in weights))
                    self.assertAlmostEqual(sum(weights), 1.0, places=5)
                    counts.update(ids)
                traces[key].append(counts)
        self.assertEqual(len(traces), 54)
        seen = defaultdict(set)
        with (DATA / "paired.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = int(row["seed"]), int(row["rows"]), row["routing"]
                self.assertNotIn(row["plan"], seen[key])
                seen[key].add(row["plan"])
                layers = traces[key]
                self.assertEqual(len(layers), int(row["layers"]))
                self.assertEqual(sum(map(len, layers)), int(row["active"]))
                for b in (16, 32, 64):
                    slots = sum(math.ceil(n / b) * b for layer in layers for n in layer.values())
                    self.assertEqual(slots, int(row[f"slots{b}"]))
                for field in SAMPLES:
                    self.assertTrue(0 < float(row[field]) < math.inf)
                self.assertEqual(float(row["rel_l2"]), 0)
        self.assertEqual(set(seen), set(traces))
        for plans in seen.values():
            self.assertEqual(plans, set(PLANS))

    def test_reject_incomplete_group(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize("seed,rows,routing,plan\n9,32,random,m8\n")
