"""Combine full code histograms with stratified frame sizes. No inference."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decode_cost import estimate, FORMATS

FORMATS_BY_NAME = {0:'F32', 30:'BF16', 3:'Q4_1', 8:'Q8_0', 12:'Q4_K', 13:'Q5_K', 23:'IQ4_XS'}
BITS = {3:4, 8:8, 12:4, 13:5, 23:4}
LOOKUP = {'per_layer_token_embd.weight', 'token_embd.weight'}


def summarize(rows, samples):
    if rows.keys() != samples.keys() or len(rows) != 912:
        raise ValueError('Expected 912 matching v6 tensor records')
    totals = defaultdict(Counter)
    for name, row in rows.items():
        sample = samples[name]
        if any(row[k] != sample[k] for k in ['dims','size','offset','kind']):
            raise ValueError(name)
        kind, size, dims = row['kind'], row['size'], row['dims']
        count = math.prod(dims)
        block, width = FORMATS[kind]
        assert count*width == size*block
        label = FORMATS_BY_NAME[kind]
        whole = Counter(tensors=1, raw=size, weights=count)
        ratios = dict(h_codes=1, h_all=1, zstd=1, rans=1, split=1)
        if kind in BITS:
            assert 0 <= row['H'] <= BITS[kind] and 0 < sample['sample'] <= size
            code_bits = row['H']*count
            ratios['h_codes'] = 1-(BITS[kind]*count-code_bits)/(8*size)
            ratios['h_all'] = (code_bits+row['meta_bits_per_block']*(count//block))/(8*size)
            whole.update(quant_weights=count, code_bits=code_bits, frames=sample['frames'], sample=sample['sample'],
                         sampled_split=sample['split'], sampled_rans=sample['rans'], sampled_zstd=sample['zstd'], scanned=size)
            for codec in ('zstd','rans','split'):
                ratios[codec] = sample[codec]/sample['sample']
        for k, ratio in ratios.items():
            whole[k] = size*ratio
        totals['all'] += whole
        totals['format/'+label] += whole
        if name.startswith('blk.40.'):
            totals['predictor'] += whole
            continue
        totals['main'] += whole
        key = re.sub(r'^blk\.\d+\.', '', name)
        # Reuse the project's single-row (8K context) traffic model. Only
        # count compressed bytes on homogeneous, fully consumed block ranges.
        groups = estimate([(key,dims,kind,1)],8192,170)['groups']
        group = next(iter(groups))
        read = groups[group]['read']
        eligible = size//32 if '_exps.' in key else size
        if kind not in BITS or key in LOOKUP:
            eligible = 0
        if 'down_inject' in key:  # last 4 rows stored as F32 at runtime
            eligible -= 4*8192*34//32
        assert 0 <= eligible <= read
        active = Counter(raw=read)
        for k, ratio in ratios.items():
            active[k] = read-eligible+eligible*ratio
        for prefix in ('step', 'step/'+group, 'step_format/'+label):
            totals[prefix] += active
    return dict(sorted(totals.items()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    folder = p.parse_args().folder
    rows, samples = (json.loads((folder/f'{n}.json').read_text()) for n in ('entropy','sample'))
    summary = summarize(rows,samples)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Group                   MB    H/code  H+raw_meta  H+meta   Zstd    rANS    split    split MB saved')
    for k, v in summary.items():
        n = v['raw']
        print(f"{k:20} {n/1e6:8.2f} {v['code_bits']/max(1,v['quant_weights']):7.4f}",
              *(f"{1-v[m]/n:8.2%}" for m in ('h_codes','h_all','zstd','rans','split')),
              f"{(n-v['split'])/1e6:10.3f}")
