"""Aggregate Splash streaming and speculative-decoding counters by version."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from splash_steady import throughput


def read_run(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({r["label"] for r in rows}) == len(rows)
    return [r for r in rows if not r["label"].startswith("warm-")]


def summary(label, rows):
    count, tokens, ms, speed = throughput(rows)
    spec = [r["metrics"]["speculation"] for r in rows]
    cycles = sum(s["cycles"] for s in spec)
    drafts = sum(s["drafted_tokens"] for s in spec)
    accepted = sum(s["accepted_draft_tokens"] for s in spec)
    assert 0 < cycles <= drafts and accepted <= drafts
    assert len({r["version"] for r in rows}) == 1
    return {
        "task": label,
        "version": rows[0]["version"],
        "requests": count,
        "output": sum(r["completion"] for r in rows),
        "stream_tokens": tokens,
        "stream_ms": ms,
        "tps": speed,
        "median_tps": median(r["metrics"]["request_latency"]["stream_tokens_per_second"] for r in rows),
        "wall_ms": sum(r["wall_ms"] for r in rows),
        "median_ttft_ms": median(r["ttft_ms"] for r in rows),
        "proposals": drafts,
        "accepted": accepted,
        "cycles": cycles,
        "proposals_per_cycle": drafts / cycles,
        "acceptance_pct": 100 * accepted / drafts,
        "tokens_per_cycle": 1 + accepted / cycles,
        "decode_read_GB": sum(r["decode_read_bytes"] for r in rows) / 1e9,
        "cached": sum(r["metrics"]["cache"]["matched_tokens"] for r in rows),
        "slots": "|".join(str(x) for x in sorted({r["slots"] for r in rows})),
    }


def groups(rows):
    regular = [r for r in rows if r["label"].split("-")[0] in ("zh", "tech", "json", "code")]
    if regular:
        yield "mixed", regular
        if others := [r for r in regular if r["label"] != "zh-2"]:
            yield "without-zh-2", others
    for task in ("zh", "tech", "code", "json", "copy", "long"):
        sub = [r for r in rows if r["label"].startswith(task + "-")]
        if sub:
            yield task, sub
    yield "all", rows


def compare(runs):
    paired = []
    for a, b in ((1, 2), (4, 3)):
        if not (a in runs and b in runs):
            continue
        other = {r["label"]: r for r in runs[b]}
        for x in runs[a]:
            if x["label"] not in other:
                continue
            y = other[x["label"]]
            assert x["prompt"] == y["prompt"]
            same = all(x[k] == y[k] for k in ("text_sha256", "completion", "finish"))
            paired.append((x, y, same))
    return paired


def write(name, data):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    runs = {int(p.name[0]): read_run(p) for p in sorted(HERE.glob("[1-4]-1.9.*.jsonl"))}
    pairs = compare(runs)
    out = []
    for i in (0, 1):
        rows = [p[i] for p in pairs]
        out += [summary(k, v) for k, v in groups(rows)]
        matched = [
            p[i]
            for p in pairs
            if p[2] and p[0]["label"].split("-")[0] in ("zh", "tech", "json", "code")
        ]
        if matched:
            out.append(summary("mixed-matched", matched))
    for r in out:
        print(
            r["version"],
            r["task"],
            r["requests"],
            *(
                round(r[k], 3)
                for k in (
                    "tps",
                    "acceptance_pct",
                    "tokens_per_cycle",
                    "proposals_per_cycle",
                    "median_ttft_ms",
                    "decode_read_GB",
                )
            ),
            r["slots"],
        )
    if len(runs) == 4 and all(len(g) == 10 for g in runs.values()):
        assert len(pairs) == 20
        write("summary.csv", out)
        write(
            "runs.csv",
            [dict(run=n, **summary(k, v)) for n, run in runs.items() for k, v in groups(run)],
        )
        write(
            "pairs.csv",
            [
                dict(
                    pair=f"{x['run']}-{y['run']}",
                    task=x["label"],
                    same_text=same,
                    **{
                        f"{k}_{i}": v
                        for i, r in enumerate((x, y), 1)
                        for k, v in summary(x["label"], [r]).items()
                        if k
                        in (
                            "tps",
                            "acceptance_pct",
                            "tokens_per_cycle",
                            "median_ttft_ms",
                            "output",
                            "decode_read_GB",
                        )
                    },
                )
                for x, y, same in pairs
            ],
        )
