"""macOS single-reader paired PLE block test. Usage: python3 ple_ssd_compare.py EXTERNAL INTERNAL"""
import csv
import fcntl
import os
from pathlib import Path
import random
import sys
import time


def main(external, internal):
    if external.stat().st_dev == internal.stat().st_dev:
        raise ValueError("Tests require distinct volumes")
    size = external.stat().st_size
    if internal.stat().st_size != size:
        raise ValueError("Mismatched shard sizes")
    rng = random.Random(20261224)
    offsets = rng.sample(range(4096, size - 4095, 4096), 256)
    rows = csv.writer(sys.stdout, lineterminator="\n")
    rows.writerow(["batch", "offset", "external_us", "internal_us"])
    with external.open("rb", buffering=0) as a, internal.open("rb", buffering=0) as b:
        for f in (a,b):
            fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        for batch in range(8):
            group = offsets[batch * 32:(batch + 1) * 32]
            samples = {}
            for f in ((a, b) if batch % 2 == 0 else (b, a)):
                data = []
                fd = f.fileno()
                for pos in group:
                    start = time.perf_counter_ns()
                    block = os.pread(fd, 4096, pos)
                    data.append((block, (time.perf_counter_ns() - start) / 1000))
                samples[f] = data
            for pos, (x, t1), (y, t2) in zip(group, samples[a], samples[b]):
                if len(x) != 4096 or x != y:
                    raise ValueError(f"Block mismatch at {pos}")
                rows.writerow([batch, pos, t1, t2])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
