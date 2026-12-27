"""Audit the four modes of the private single-request experiment. No server access."""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

ORDER = (0, 1, 3, 2, 2, 3, 1, 0, 1, 2, 0, 3, 3, 0, 2, 1)
NAMES = ('base', 'single', '1438', 'both')
LOG = re.compile(r'OLLUPI_AB id=(\d+) mode=(\d+) previous_s1=(\d+) previous_s2=(\d+) previous_empty=(\d+) previous_single=(\d+)')


def collect(directory):
    rows = [json.loads(line) for line in (directory/'requests.jsonl').read_text().splitlines()]
    events = [tuple(map(int, m.groups())) for m in LOG.finditer((directory/'server.log').read_text())]
    if len(rows) != 75 or [event[0] for event in events] != list(range(1,76)):
        raise ValueError("Expected nine setup requests, 32 copy/code pairs, one flush pair")
    for idx, row in enumerate(rows[9:73], 9):
        request, mode = events[idx][:2]
        group = (idx-9)//2
        task = ('copy', 'code')[(idx-9)%2]
        if mode != ORDER[group%16] or row['label'] != f'hot{task}-{group}':
            raise ValueError(f"Wrong test order for request {request}")
        s1, s2, zero, one = events[idx+1][2:]
        if not (s1 if mode & 1 else s2) or (s2 if mode & 1 else s1):
            raise ValueError(f"Missing or mixed split path for request {request}: {s1}/{s2}")
        metrics = row['metrics']
        counts = metrics['speculation']
        yield dict(request=request, block=group//4, task=task, build=NAMES[mode],
                   s1=s1, s2=s2, zero=zero, one=one, cycles=counts['cycles'],
                   proposed=counts['drafted_tokens'], accepted=counts['accepted_draft_tokens'],
                   stream_tps=metrics['request_latency']['stream_tokens_per_second'],
                   wall_ms=row['wall_ms'], ttft_ms=row['ttft_ms'], decode_read_bytes=row['decode_read_bytes'],
                   completion=row['completion'], prompt=row['prompt'], matched=metrics['cache']['matched_tokens'],
                   finish=row['finish'], sha256=row['text_sha256'])


def summarize(rows):
    for task in ('copy','code'):
        grouped = {(r['block'],r['build']):r for r in rows if r['task']==task}
        for build in NAMES:
            pairs = [(grouped[i,'base'],grouped[i,build]) for i in range(8)]
            keys = ('sha256','completion','prompt','finish','matched')
            match = [(a,b) for a,b in pairs if all(a[k]==b[k] for k in keys)]
            strict = [(a,b) for a,b in match if a['cycles']==b['cycles']]
            def gain(ps):
                changes = [100*(b['stream_tps']/a['stream_tps']-1) for a,b in ps]
                return None if not changes else round(median(changes),3)
            yield dict(task=task, build=build, median_tps=round(median(r['stream_tps'] for _,r in pairs),3),
                       median_wall_ms=round(median(r['wall_ms'] for _,r in pairs),2),
                       matched=len(match), matched_gain_pct=gain(match),
                       matched_wins=sum(b['stream_tps']>a['stream_tps'] for a,b in match),
                       same_cycles=len(strict), same_cycles_gain_pct=gain(strict))


def save(path, items):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(items)


if __name__ == '__main__':
    src, dst = map(Path,sys.argv[1:])
    data = list(collect(src))
    save(dst/'paired.csv',data)
    save(dst/'paired-summary.csv',list(summarize(data)))
