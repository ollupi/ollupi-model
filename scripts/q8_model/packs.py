"""Collect only validated Q8 scale packs from one engine run, including view sizes."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("log", type=Path)
args = p.parse_args()
groups = Counter()
request = 0
for line in args.log.read_text(errors="replace").splitlines():
    if m := re.search(r"Q8RUN id=(\d+)", line):
        request = int(m[1])
    if m := re.search(r"Q8PACK layout=(\w+) blocks=(\d+) shift=(\d+) bytes=(\d+)", line):
        n, shift, size = map(int, m.groups()[1:])
        expected = n * 5 // 4 + 16 + 2048 * (1 + ((n-1) >> shift))
        if size != expected:
            raise ValueError(line)
        groups[request, m[1], n, shift, size] += 1
if not groups:
    raise ValueError("no validated packs")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["request", "layout", "blocks", "shift", "bytes", "count"])
for key, count in sorted(groups.items()):
    writer.writerow([*key, count])
