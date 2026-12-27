"""Aggregate completed, warmed Splash requests by actual time spent generating."""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
import sys


def throughput(rows):
    """Use the same interval as Splash's stream_tokens_per_second."""
    tokens = 0
    milliseconds = 0.0
    for row in rows:
        metrics = row["metrics"]
        n = metrics["decode"]["tokens"]
        timing = metrics["request_latency"]
        ms = timing["first_token_to_done_ms"]
        if ms <= 0 or n <= 0 or not isclose(n * 1000 / ms, timing["stream_tokens_per_second"], rel_tol=1e-5):
            raise ValueError(f"Invalid stream counters for {row['label']}")
        tokens += n
        milliseconds += ms
    return len(rows), tokens, milliseconds, tokens * 1000 / milliseconds


def measurements(folder):
    def load(name):
        with (folder / (name + ".jsonl")).open() as f:
            return [json.loads(line) for line in f]

    # This run has its own warmup, setup and flush requests. Use only audited IDs.
    paired = load("paired")
    with (folder / "paired.csv").open() as f:
        for record in csv.DictReader(f):
            row = paired[int(record["request"]) - 1]
            task = record["task"]
            if not row["label"].startswith("hot" + task + "-") or row["text_sha256"] != record["sha256"]:
                raise ValueError("Paired manifest and requests do not match")
            yield "paired", record["build"], task, row

    for name in ("run-base", "run-1445", "run-1438", "baseline", "run-1441", "run-1459"):
        for row in load(name):
            kind, _, index = row["label"].partition("-")
            if kind in ("copy", "code") and index != "0":
                yield "repeat", name, kind, row
            elif kind in ("hotcopy", "hotcode"):
                yield "extended", name, kind[3:], row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for stage, version, task, row in measurements(args.folder):
        groups[stage, version, task].append(row)
        groups[stage, version, "combined"].append(row)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["stage","version","task","requests","decode_tokens","decode_ms","steady_tok_s"])
    for key, rows in groups.items():
        n, tokens, ms, tps = throughput(rows)
        writer.writerow([*key, n, tokens, round(ms, 4), round(tps, 4)])


if __name__ == "__main__":
    main()
