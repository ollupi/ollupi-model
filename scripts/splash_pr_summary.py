"""Summarize the user-visible timings and per-cycle metrics from splash_pr_ab.py."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


def cases(rows):
    groups = defaultdict(list)
    for r in rows:
        kind, _, index = r['label'].partition("-")
        if kind == 'warmup' or (kind in ('code', 'copy') and index == '0'):
            continue
        if kind == 'follow':
            kind += '-edit' if int(index) % 2 else '-exact'
        groups[kind].append(r)
    return groups


def summarize(label, kind, rows, ref):
    # As in Splash PR 1430, use ratios of totals. Each cycle can commit a bonus token.
    drafts = [r['metrics']['speculation'] for r in rows if 'speculation' in r['metrics']]
    cycles = sum(d['cycles'] for d in drafts)
    proposed = sum(d['drafted_tokens'] for d in drafts)
    accepted = sum(d['accepted_draft_tokens'] for d in drafts)
    latency = [r['metrics']['request_latency'] for r in rows]
    speeds = [d['stream_tokens_per_second'] for d in latency if 'stream_tokens_per_second' in d]
    pairs = [(r, ref[r['label']]) for r in rows if r['label'] in ref]
    def same(a, b):
        return all(a[k] == b[k] for k in ('completion', 'finish', 'text_sha256', 'prompt'))
    return dict(build=label, case=kind, requests=len(rows), matched=sum(same(a,b) for a,b in pairs),
                compared=len(pairs), slots=','.join(map(str, sorted({r['slots'] for r in rows}))),
                median_ttft_ms=median(r['ttft_ms'] for r in rows),
                median_wall_ms=median(r['wall_ms'] for r in rows),
                median_stream_tps=median(speeds) if speeds else None,
                median_prefill_tokens=median(r['metrics']['prefill']['tokens'] for r in rows),
                median_cached=median(r['metrics']['cache']['matched_tokens'] for r in rows),
                prefill_read_MB=sum(r['prefill_read_bytes'] for r in rows)/1e6,
                decode_read_MB=sum(r['decode_read_bytes'] for r in rows)/1e6,
                cycles=cycles, proposals_per_cycle=proposed/cycles if cycles else None,
                acceptance=accepted/proposed if proposed else None,
                tokens_per_cycle=1+accepted/cycles if cycles and proposed else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='+', type=Path, help="First file is the reference. run-base.jsonl supplies missing labels.")
    args = p.parse_args()
    writer = None
    ref = {}
    inputs = {}
    for path in args.files:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows or len(set(r['label'] for r in rows)) != len(rows):
            raise ValueError(f"empty or duplicate rows in {path}")
        inputs[path] = rows
        if path == args.files[0] or path.stem == 'run-base':
            for r in rows:
                ref.setdefault(r['label'], r)
    for path, rows in inputs.items():
        for case, group in cases(rows).items():
            row = summarize(path.stem, case, group, ref)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow({k:round(v, 5) if isinstance(v, float) else v for k,v in row.items()})


if __name__ == '__main__':
    main()
