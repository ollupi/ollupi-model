import unittest
from pathlib import Path
from statistics import median

from splash_m6_ab import analyze, collect

DATA = Path(__file__).resolve().parents[1] / "notes/2026-12-22-splash-m6"


class SplashM6Test(unittest.TestCase):
    def test_paired_timing_log(self):
        for name in ("ab.csv", "repeat.csv"):
            groups = analyze((DATA / name).read_text())
            for m, values in groups.items():
                self.assertEqual(len(values), 216)
                self.assertEqual(sum(r["order"] == "AB" for r, _ in values), 108)
                for r, diff in values:
                    self.assertEqual(int(r["stock_dispatches"]), 5 if m == 256 else 6)
                    self.assertEqual(int(r["tuned_dispatches"]), 6 if m == 342 else 5)
                    self.assertAlmostEqual(diff, (1 - float(r["tuned_us"]) / float(r["stock_us"])) * 100)
        first = analyze((DATA / "ab.csv").read_text())
        self.assertEqual(round(median(x for _, x in first[288]), 2), 2.84)

    def test_invalid_capture(self):
        sample = "AB,q4k,q5k,41,257,random,1,AB,6,5,3500,3400"
        for msg, rows in [("Missing", [sample]), ("duplicate", [sample, sample]),
                          ("dispatch", [sample.replace(",6,5,", ",6,6,")]),
                          ("timing", [sample.replace("3500", "nan")])]:
            with self.assertRaisesRegex(ValueError, msg):
                analyze(collect(rows))
