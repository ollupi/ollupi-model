"""Compare stock and patched Splash plans in one process on a 12-core M6."""
import argparse
from collections import defaultdict
import csv
import io
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from moe_metal import run_benchmarks

REVISION = "5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd"
PATCH = Path(__file__).resolve().parents[1] / "patches/splash-1.9.0-m6-moe.patch"
FORMATS = (("q4k", "q5k", "q80"), ("q5k", "q6k", "q80"), ("q4k", "q6k", "q80"))
ROWS = (256, 257, 288, 320, 341, 342)
SEEDS = (41, 53, 67)
ROUTES = ("random", "pooled")
ROUNDS = 12
HEADER = "gate,down,seed,rows,routing,round,order,stock_dispatches,tuned_dispatches,stock_us,tuned_us"


def collect(outputs):
    records = [line[3:] for output in outputs for line in output.splitlines() if line.startswith("AB,")]
    return "\n".join([HEADER, *records]) + "\n"


def run(source):
    # Use the requested revision in an isolated tree, even if the original checkout has edits.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "splash"
        subprocess.run(["git", "clone", "-q", "--no-checkout", "--no-local",
                        source.resolve(), root], check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", REVISION], cwd=root, check=True)
        subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
        return collect(run_benchmarks(root, "splash_m6_ab.inc", ROUNDS, FORMATS))


def analyze(data):
    expected = set(product([(g, d) for g, d, _ in FORMATS], SEEDS, ROWS, ROUTES, range(1, ROUNDS + 1)))
    groups = defaultdict(list)
    for r in csv.DictReader(io.StringIO(data)):
        fmt = (r["gate"], r["down"])
        seed, m, trial = int(r["seed"]), int(r["rows"]), int(r["round"])
        key = fmt, seed, m, r["routing"], trial
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate sample {key}")
        expected.remove(key)
        a, b = float(r["stock_us"]), float(r["tuned_us"])
        if not (0 < a and 0 < b and isfinite(a) and isfinite(b)):
            raise ValueError(f"Bad timing {key}")
        if r["order"] != ("BA" if (trial + 1 + seed // 2) % 2 else "AB"):
            raise ValueError(f"Unexpected timing order {key}")
        if int(r["stock_dispatches"]) - int(r["tuned_dispatches"]) != int(257 <= m <= 341):
            raise ValueError(f"Wrong dispatch count {key}")
        groups[m].append((r, 100 * (a - b) / a))
    if expected:
        raise ValueError(f"Missing {len(expected)} samples")
    return groups


def describe(groups):
    print("rows  pairs   median saving   random   pooled   faster")
    for m in ROWS:
        values = groups[m]
        by_route = [median(x for r, x in values if r["routing"] == route) for route in ROUTES]
        print(f"{m:4} {len(values):6} {median(x for _, x in values):+13.2f}%",
              *(f"{x:+7.2f}%" for x in by_route), f"{sum(x > 0 for _, x in values):6}")
    for label, changed in [("changed", True), ("control", False)]:
        diffs = [x for m in ROWS if (257 <= m <= 341) == changed for _, x in groups[m]]
        print(f"{label}  n={len(diffs)}  median={median(diffs):+.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--splash", type=Path, help="Local Git clone containing Splash 1.9.0")
    args = parser.parse_args()
    if args.splash:
        if args.csv.exists():
            parser.error("Choose a new output path")
        data = run(args.splash)
        groups = analyze(data)
        with args.csv.open("x") as f:
            f.write(data)
    else:
        groups = analyze(args.csv.read_text())
    describe(groups)
