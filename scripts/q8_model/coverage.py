"""Compare the v6 target's expected Q8_0 scale plane sizes to the actual validated packs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def coverage(inventory, packs):
    expected, observed = Counter(), Counter()
    targets = 0
    for row in inventory:
        name, n = row['tensor'], int(row['blocks'])
        if name.startswith('blk.40.'):
            continue
        targets += 1
        if name.endswith('.attn_qkv_gate.weight'):
            # Two thirds of the outputs for QKV, one third for the output gate.
            assert n == 786432
            expected['mat', 524288] += 1
            expected['mat', 262144] += 1
        else:
            if name.endswith('_down_inject.weight'):
                assert int(row['N']) == 260
                n = 256 * int(row['K']) // 32
            expected['embed' if name == 'token_embd.weight' else 'mat', n] += 1
    if targets != 416:
        raise ValueError('Unexpected v6 inventory')
    for row in packs:
        observed[row['layout'], int(row['blocks'])] += int(row['count'])
    if expected - observed:
        raise ValueError(f'Missing scale planes by shape: {expected - observed}')
    # No ambiguity in counting dictionary bytes for this particular v6 plan.
    if any(k in expected for k in observed - expected):
        raise ValueError('Overlapping view sizes')
    plane_bytes = sum(int(p['bytes'])*int(p['count']) for p in packs
                      if (p['layout'], int(p['blocks'])) in expected)
    blocks = sum(n * count for (_, n), count in expected.items())
    return dict(targets=targets, expected_views=sum(expected.values()), blocks=blocks,
                original_scale_bytes=blocks*2, packed_scale_bytes=plane_bytes,
                total_sidecar_bytes=sum(int(p['bytes'])*int(p['count']) for p in packs),
                extra_views=sum((observed - expected).values()),
                last_pack_request=max(int(p['request']) for p in packs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('packs', type=Path, nargs='+')
    args = parser.parse_args()
    with args.inventory.open() as f:
        inventory = list(csv.DictReader(f))
    result = {}
    for path in args.packs:
        with path.open() as f:
            result[path.stem] = coverage(inventory, list(csv.DictReader(f)))
    print(json.dumps(result, indent=2))
