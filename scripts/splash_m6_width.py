"""Compare separate, wide and chained Splash MoE passes with identical routes."""
import argparse
import csv
from itertools import permutations, product
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from moe_metal import run_benchmarks
from splash_m6_ab import FORMATS, SEEDS, ROUTES, ROUNDS

ROWS = (288, 341, 342, 384, 512, 768, 1024, 2048)
GRID = (("iq2xxs", "iq3xxs", "q80"),)
FIELDS = ("separate_us", "wide_us", "chained_us")


def read_groups(file, formats=FORMATS):
    expected = set(product([(g, d) for g, d, _ in formats], SEEDS, ROWS, ROUTES, range(1, ROUNDS + 1)))
    orders = defaultdict(Counter)
    groups = defaultdict(list)
    for r in csv.DictReader(file):
        n = int(r["rows"])
        key = (r["gate"], r["down"]), int(r["seed"]), n, r["routing"], int(r["round"])
        if key not in expected:
            raise ValueError(f"Unexpected sample {key}")
        expected.remove(key)
        orders[key[:-1]][r["order"]] += 1
        times = tuple(float(r[f]) for f in FIELDS)
        if not all(isfinite(x) and x > 0 for x in times):
            raise ValueError(f"Invalid time for {key}")
        groups[n].append(times)
    if expected:
        raise ValueError(f"Missing {len(expected)} timing triples")
    target = Counter({"".join(p): ROUNDS // 6 for p in permutations("012")})
    if any(freq != target for freq in orders.values()):
        raise ValueError("Unbalanced timing order")
    return groups


def describe(groups):
    print("rows  single_ms  wide_ms  chain_ms   chain/single-1   chain/wide-1   wide wins")
    for n in ROWS:
        samples = groups[n]
        times = [median(xs) / 1000 for xs in zip(*samples)]
        deltas = [median(100 * (s[2] / s[i] - 1) for s in samples) for i in range(2)]
        print(f"{n:4}", *(f"{x:8.3f}" for x in times), *(f"{d:+14.2f}%" for d in deltas),
              f"{sum(w < c for _, w, c in samples):6}/{len(samples)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--splash", type=Path, help="Unpatched Splash 1.9.0 checkout")
    parser.add_argument("--grid", action="store_true", help="Use synthetic IQ2_XXS / IQ3_XXS instead of Qwen4 formats")
    args = parser.parse_args()
    formats = GRID if args.grid else FORMATS
    if args.splash:
        if args.csv.exists():
            parser.error("Choose a new output file")
        outputs = run_benchmarks(args.splash.resolve(), "splash_m6_width.inc", ROUNDS, formats)
        records = [line[6:] for out in outputs for line in out.splitlines() if line.startswith("WIDTH,")]
        header = "gate,down,seed,rows,routing,round,order," + ",".join(FIELDS)
        read_groups([header, *records], formats)
        with args.csv.open("x") as f:
            f.write("\n".join([header, *records]) + "\n")
    with args.csv.open() as inp:
        describe(read_groups(inp, formats))
