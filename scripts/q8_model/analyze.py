"""Summarize global throughput and matched pairs for the single-process Q8_0 experiment."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median,quantiles
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from splash_steady import throughput

def matches(a,b,strict=False):
    if any(a[k]!=b[k] for k in ('text_sha256','completion','finish','prompt')):
        return False
    if strict:
        x,y=a['metrics'],b['metrics']
        return (x['cache']['matched_tokens']==y['cache']['matched_tokens'] and
                all(x['speculation'][k]==y['speculation'][k] for k in
                    ('cycles','drafted_tokens','accepted_draft_tokens')))
    return True


def compare(path, *repeats):
    rows=[]
    for source in (path, *repeats):
        for r in map(json.loads,source.read_text().splitlines()):
            if r['block'] >= 0:
                r['block']=(source.stem,r['block'])
                rows.append(r)
    name='pooled' if repeats else path.stem
    if not rows or len(rows)%6 or {r['task'] for r in rows} != {'copy','code','zh'}:
        raise ValueError('incomplete measurement')
    if len(rows) != 6*len({r['block'] for r in rows}):
        raise ValueError('incomplete blocks')
    modes=sorted({r['mode'] for r in rows})
    assert modes in [[0,1],[0,2]]
    for r in rows:
        assert r['changed']==[0,r['column']+r['matrix']+r['embed'],r['column']][r['mode']]
    for task in ['copy','code','zh','all']:
        group=[r for r in rows if task in ('all',r['task'])]
        pairs={}
        for r in group:
            key=r['block'],r['task']
            assert r['mode'] not in pairs.setdefault(key,{})
            pairs[key][r['mode']]=r
        p=[(d[0],d[modes[1]]) for d in pairs.values()]
        assert p
        same=[(a,b) for a,b in p if matches(a,b)]
        strict=[(a,b) for a,b in same if matches(a,b,True)]
        def rate(sample):
            return [throughput([x[i] for x in sample])[3] for i in [0,1]]
        x,y=rate(p)
        def gain(seq):
            a,b=rate(seq)
            return 100*(b/a-1)
        # Cluster by AB/BA block, preserving all tasks and both versions.
        blocks=sorted({a['block'] for a,b in p})
        clusters=[[pair for pair in p if pair[0]['block']==k] for k in blocks]
        rng=random.Random(21)
        diff=[gain([pair]) for pair in p]
        gains={id(pair):v for pair,v in zip(p,diff)}
        res=[]
        medians=[]
        for _ in range(2000):
            sample=[item for cluster in rng.choices(clusters,k=len(blocks)) for item in cluster]
            res.append(gain(sample))
            medians.append(median(gains[id(pair)] for pair in sample))
        bounds=quantiles(res,n=40,method='inclusive')
        median_bounds=quantiles(medians,n=40,method='inclusive')
        def total(i,field):
            return sum(pair[i][field] for pair in p)
        tokens = [sum(pair[i]['metrics']['decode']['tokens'] for pair in p) for i in [0,1]]
        gpu = [total(i,'decode_gpu_ms')/tokens[i] for i in [0,1]]
        yield dict(test=name,task=task,pairs=len(p),base=round(x,3),packed=round(y,3),
                   gain_pct=round(gain(p),3),lo=round(bounds[0],3),hi=round(bounds[-1],3),
                   median_pct=round(median(diff),3),wins=sum(v>0 for v in diff),
                   median_lo=round(median_bounds[0],3),median_hi=round(median_bounds[-1],3),
                   output_match=len(same),strict=len(strict),
                   strict_pct=round(gain(strict),3) if strict else None,
                   tokens_base=tokens[0],tokens_test=tokens[1],
                   gpu_ms_per_token_base=round(gpu[0],4),gpu_ms_per_token_test=round(gpu[1],4),
                   expert_read_base=total(0,'decode_read_bytes'),expert_read_test=total(1,'decode_read_bytes'),
                   col_test=total(1,'column'),matrix_test=total(1,'matrix'),embed_test=total(1,'embed'),
                   other_base=sum(a['other'] for a,b in p),other_test=sum(b['other'] for a,b in p))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',nargs='+',type=Path)
    parser.add_argument('--pool',nargs='+',type=Path,help='also aggregate identical protocols from distinct runs')
    args=parser.parse_args()
    items=[r for path in args.data for r in compare(path)]
    if args.pool:
        if len(set(args.pool))<2:
            parser.error('pool at least two distinct runs')
        items.extend(compare(*args.pool))
    writer=csv.DictWriter(sys.stdout,fieldnames=items[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(items)
