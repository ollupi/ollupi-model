"""Compare Splash 1.9.1 and PR 1438 on macOS. No model or storage I/O in timing."""
import argparse
import csv
from pathlib import Path
from statistics import median
import subprocess
import tempfile

BASE = "4250b8664936b2cfb21d556bea517c9dfe1961a8"
FAST = "c3e239e90a9a8b70c879e0efe12e9a2a89497f21"
BENCH = r"""
#include "model/SsdReaders.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace splash::model;
int main() {
  SsdReaders pool(kSsdReaders);
  std::atomic<size_t> calls{0};
  SsdReaders::Task task = [&](size_t i) { calls.fetch_add(i+1, std::memory_order_relaxed); };
  for (size_t count : {0, 1, 2}) {
    const int runs = count == 2 ? 2000 : 100000;
    SsdReaders::Tally tally{9, 9};
    for (int i = 0; i < 1000; ++i) pool.run(count, task, &tally);
    calls = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) pool.run(count, task, &tally);
    const auto stop = std::chrono::steady_clock::now();
    if (calls != runs * count * (count+1) / 2 || tally.retries || tally.failures)
      throw std::runtime_error("wrong callbacks or tally");
    std::cout << count << " " << runs << " "
              << std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count() << "\n";
  }
}
"""


def build(repo, dest, rev):
    (dest / "model").mkdir(parents=True)
    for source, paths in [(rev, ["runtime/model/SsdReaders.cpp", "runtime/model/SsdReaders.hpp"]),
                          (FAST, ["dev/tests/engine/TestChecks.hpp", "dev/tests/engine/ssd_readers_test.cpp"])]:
        for path in paths:
            data = subprocess.check_output(["git", "-C", repo, "show", f"{source}:{path}"])
            target = dest / ("model" if path.startswith("runtime/") else "") / Path(path).name
            target.write_bytes(data)
    (dest / "bench.cpp").write_text(BENCH)
    flags = ["xcrun", "clang++", "-std=c++20", "-O3", "-pthread", "-I."]
    subprocess.run(flags + ["-c", "model/SsdReaders.cpp"], cwd=dest, check=True)
    for source, name in [("ssd_readers_test.cpp", "test"), ("bench.cpp", "bench")]:
        subprocess.run(flags + [source, "SsdReaders.o", "-o", name], cwd=dest, check=True)
    subprocess.run([dest / "test"], check=True, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Splash git repository containing both pinned commits")
    parser.add_argument("csv", type=Path, help="New file for raw measurements")
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for version, rev in [("A", BASE), ("B", FAST)]:
            build(args.repo, root / version, rev)
        for pair in range(12):
            for version in ("AB" if pair % 2 == 0 else "BA"):
                output = subprocess.check_output([root / version / "bench"], text=True, timeout=30)
                for line in output.splitlines():
                    count, runs, ns = map(int, line.split())
                    rows.append((pair+1, version, count, runs, ns, ns/runs))
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pair", "variant", "pieces", "runs", "total_ns", "ns_per_call"])
        writer.writerows(rows)
    for count in range(3):
        a, b = [[r[-1] for r in rows if r[1] == v and r[2] == count] for v in "AB"]
        saved = [x-y for x, y in zip(a, b)]
        print(f"{count} pieces, A {median(a):.1f} ns, B {median(b):.1f} ns, "
              f"paired saving {median(saved):.1f} ns, wins {sum(x>0 for x in saved)}/{len(saved)}")


if __name__ == "__main__":
    main()
