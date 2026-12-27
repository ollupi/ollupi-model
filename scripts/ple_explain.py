"""Replay the Qwen4 PLE hash and check two saved Decode windows, offline."""
import json
import sys
from pathlib import Path

NOTES = Path(__file__).resolve().parents[1] / "notes"
DATA = NOTES / "2026-12-24-ple"


def lookup(meta, ids):
    """Qwen4Steps.cpp::qwen4PleRows, final position, IDs in text order."""
    if not ids or not all(0 <= x < 248320 for x in ids):
        raise ValueError("Supply valid Qwen4 token IDs in text order")
    eos = meta["eos_token_id"]
    multipliers = meta["layer_multipliers"]
    width = meta["heads_per_ngram"]
    mixed = ids[-1] * multipliers[0]
    cut = False
    for back in range(1, meta["ngram_size"]):
        cut = cut or len(ids) <= back or ids[-1 - back] == eos
        token = eos if cut else ids[-1 - back]
        mixed ^= token * multipliers[back]
        heads = range((back - 1) * width, back * width)
        rows = [meta["head_offsets"][h] + mixed % meta["head_vocab_sizes"][h]
                for h in heads]
        print(f"{back + 1}-gram  mixed={mixed}  rows={rows}")


def report(before, after):
    """Require a continuous Decode window and balanced read counters at the ends."""
    a, b = before["table"], after["table"]
    assert before["active"] == after["active"] == 1
    assert before["requests"] == after["requests"]
    assert before["weights"] == after["weights"] and not before["weights"]["released"]
    assert a["prefill"] == b["prefill"]
    assert before["metrics"]["prefill_input_tokens"] == after["metrics"]["prefill_input_tokens"]
    for t in (a, b):
        assert t["evictions"] == t["read_errors"] == t["read_retries"] == 0
        assert t["prefetch_dropped_rows"] == 0 and not t["poisoned"]
        assert t["read_bytes"] == 80 * (t["prefill"]["read_rows"] +
                                      t["decode"]["read_rows"] + t["prefetch_read_rows"])
    growth = b["cached_rows"] - a["cached_rows"]
    ahead = b["prefetch_read_rows"] - a["prefetch_read_rows"]
    delta = {k: b["decode"][k] - a["decode"][k] for k in
             ("stages", "read_stages", "requested_rows", "unique_rows", "hit_rows", "read_rows")}
    assert delta["unique_rows"] == delta["hit_rows"] + delta["read_rows"]
    reads = ahead + delta["read_rows"]
    assert 0 < growth <= reads
    stage = b["decode"]["stage_ms"]["total"] - a["decode"]["stage_ms"]["total"]
    tokens = after["metrics"]["decode_output_tokens"] - before["metrics"]["decode_output_tokens"]
    print(before["time"], after["time"], f"tokens={tokens}", delta)
    print(f"prefetch={ahead} reads={reads} growth={growth} excess={reads-growth} "
          f"excess/read={1-growth/reads:.2%} stage_ms/round={stage/delta['stages']:.3f}")


if __name__ == "__main__":
    meta = json.loads((DATA / "ple-metadata.json").read_text())
    # Last three IDs at the second body token of the lesson's templated prompt.
    lookup(meta, [int(x) for x in sys.argv[1:]] or [198, 111721, 109015])
    old = NOTES / "2026-12-24-splash-memory"
    report(*(json.loads((old / f"{name}.json").read_text()) for name in ("start", "end")))
    samples = {s["time"][11:19]: s for s in map(json.loads, (DATA / "status.jsonl").read_text().splitlines())}
    report(samples["16:44:40"], samples["16:45:00"])
