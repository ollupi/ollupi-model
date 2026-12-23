"""Run paired Splash MoE plans on a Mac or summarize the captured CSV anywhere."""
import argparse
import csv
import gzip
from collections import defaultdict
from hashlib import sha256
import io
from pathlib import Path
from statistics import median
import subprocess
import tempfile

BENCH = "dev/benchmarks/gguf_moe_benchmark.mm"
DIGEST = "c96606ac3a7b2cf02bb786a1383fc00d71fd11fd8f87f4ca973d313abaa15cec"
PLANS = ("m8", "m32", "matrix", "wide", "default")
SAMPLES = [f"us{i}" for i in range(1, 11)]
HEADER = ["seed", "rows", "routing", "layers", "active", "slots16", "slots32", "slots64",
          "stock", "plan", "rel_l2", *SAMPLES]


def run_benchmarks(root, include, rounds, formats):
    source = (root / BENCH).read_bytes()
    if sha256(source).hexdigest() != DIGEST:
        raise ValueError("Expected the unmodified Splash 1.9.0 GGUF MoE benchmark")
    anchor = '    printf("  rows | routing | rows per routed expert | M8 ms'
    body = Path(__file__).with_name(include).read_text()
    code = source.decode()
    if code.count(anchor) != 1:
        raise ValueError("Missing insertion point")
    subprocess.run(["make", "-j4", "build/engine-tests/gguf-moe-benchmark"], cwd=root, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "paired.mm"
        src.write_text(code.replace(anchor, body + "\n" + anchor))
        exe = Path(tmp) / "paired"
        frameworks = "Foundation Metal IOKit IOSurface AVFoundation CoreMedia CoreVideo"
        subprocess.run([
            "xcrun", "-sdk", "macosx", "clang++", "-std=c++20", "-O2", "-Wall", "-Wextra",
            "-Werror", "-Iruntime", "-Idev", "-Idev/benchmarks", "-mmacosx-version-min=26.4",
            "-fobjc-arc", src, "build/engine/libsplash.a",
            *(arg for fw in frameworks.split() for arg in ("-framework", fw)), "-o", exe
        ], cwd=root, check=True)
        outputs = []
        for gate, down, shared in formats:
            outputs.append(subprocess.check_output([
                exe, "build/splash.metallib", "tiles", "35b", str(rounds), gate, down, shared
            ], cwd=root, text=True))
        return outputs


def run(root):
    output, = run_benchmarks(root, "moe_paired.inc", len(SAMPLES), [("q4k", "q4k", "q4k")])
    lines = output.splitlines()
    print(lines[0])
    records = [line[5:] for line in lines if line.startswith("PAIR,")]
    if len(records) != 3 * 9 * 2 * len(PLANS):
        raise ValueError("Incomplete benchmark")
    traces = [line[6:] for line in lines if line.startswith("TRACE,")]
    return (",".join(HEADER) + "\n" + "\n".join(records) + "\n",
            "\n".join(traces) + "\n")


def summarize(data):
    groups = defaultdict(dict)
    for record in csv.DictReader(io.StringIO(data)):
        key = int(record["rows"]), record["routing"], int(record["seed"])
        group = groups[key]
        if record["plan"] in group:
            raise ValueError(f"Duplicate plan at {key}")
        group[record["plan"]] = record
    cases = defaultdict(list)
    for (rows, routing, _), group in sorted(groups.items()):
        if set(group) != set(PLANS):
            raise ValueError("Incomplete plan set")
        record = group["m8"]
        for plan in PLANS:
            if any(group[plan][k] != record[k] for k in HEADER[3:9]):
                raise ValueError("Route statistics or stock plan changed across variants")
        cases[rows, routing].append(group)
    print("M   route  active   fill16/32/64 (%)    m8     m32   matrix    wide default (us) stock   best  max_rel_L2")
    for (rows, routing), groups_by_seed in cases.items():
        refs = [g["m8"] for g in groups_by_seed]
        layers = sum(int(r["layers"]) for r in refs)
        active = sum(int(r["active"]) for r in refs) / layers
        routes = rows * 8 * layers
        fill = [100 * routes / sum(int(r[k]) for r in refs) for k in HEADER[5:8]]
        times = {p: median(median(float(g[p][s]) for s in SAMPLES) for g in groups_by_seed)
                 for p in PLANS}
        err = max(float(g[p]["rel_l2"]) for g in groups_by_seed for p in PLANS)
        print(f"{rows:4} {routing} {active:6.1f}", *(f"{x:5.1f}" for x in fill),
              *(f"{t:7.1f}" for t in times.values()), f"{refs[0]['stock']:>8}",
              f"{min(times, key=times.get):>7}  {err:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="File to read, or new output file with --splash")
    parser.add_argument("--splash", type=Path, help="Build and run in a full Splash 1.9.0 checkout")
    args = parser.parse_args()
    if args.splash:
        trace_path = args.csv.with_suffix(".jsonl.gz")
        if args.csv.exists() or trace_path.exists():
            parser.error("Choose a new output path")
        result, traces = run(args.splash.resolve())
        with gzip.open(trace_path, "xt") as out:
            out.write(traces)
        with args.csv.open("x") as out:
            out.write(result)
    summarize(args.csv.read_text())
