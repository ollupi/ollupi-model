"""Isolated Metal projection benchmark. Supply the first v6 GGUF shard."""
import argparse
import csv
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from weight_entropy.scan import directory
from iq4_gate.run import COMMIT, activity

LAYERS = (0, 14, 38)
NAMES = ('stock', 'fixed', 'packed', 'ans')


def build(tmp, splash):
    archive = subprocess.check_output(['git','-C',splash,'archive',COMMIT,'runtime/metal/abi',
        'runtime/metal/kernels/common','runtime/metal/kernels/decode/linear_gguf_column.metal'])
    subprocess.run(['tar','-xf','-'],cwd=tmp,input=archive,check=True)
    for src, target in [('runtime/metal/kernels/decode/linear_gguf_column.metal','stock.air'),
                        (HERE/'gdn.metal','gdn.air')]:
        subprocess.run(['xcrun','metal','-std=metal4.0','-O3','-mmacosx-version-min=26.4',
                        '-Iruntime','-c',src,'-o',target],cwd=tmp,check=True)
    subprocess.run(['xcrun','metallib','stock.air','gdn.air','-o','gdn.metallib'],cwd=tmp,check=True)
    subprocess.run(['xcrun','clang++','-std=c++20','-O3','-fobjc-arc','-Wall','-Iruntime',
                    '-framework','Metal','-framework','Foundation',HERE/'bench.mm','-o','bench'],
                   cwd=tmp,check=True)


def get_offsets(file):
    with file.open('rb') as f:
        entries={r['name']:r for r in directory(f)}
    offsets=[]
    for layer in LAYERS:
        row=entries[f'blk.{layer}.attn_qkv_gate.weight']
        if row['kind']!=8 or row['dims']!=(2048,12288):
            raise ValueError(row)
        offsets.append(str(row['offset']))
    return offsets


def status():
    try:
        return activity()
    except (OSError,KeyError,ValueError,RuntimeError):
        return None,None


def measure(tmp, model, offsets, seed, cycles, reps, wait, out, control=False):
    path=out/f'seed{seed}.csv'
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError(path)
    args=['./bench',model,*offsets,str(seed),str(cycles),str(reps),str(int(control))]
    with subprocess.Popen(args,cwd=tmp,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,text=True) as proc:
        if proc.stdout.readline().strip()!='ready':
            raise RuntimeError(proc.stderr.read())
        deadline=time.monotonic()+wait
        while True:
            inst,before=status()
            if not before or not before['active'] or time.monotonic()>deadline:
                break
            time.sleep(.15)
        start=time.time()
        raw,log=proc.communicate('\n',timeout=90)
        end=time.time()
        newinst,after=status()
        if proc.returncode:
            raise RuntimeError(log)
    quiet=bool(before and after and inst==newinst and not before['active'] and not after['active']
               and before['submitted']==after['submitted'])
    info=dict(control=control,seed=seed,commit=COMMIT,layers=LAYERS,checks=log.splitlines(),before=before,
              after=after,no_new_splash_requests=quiet,seconds=end-start,cycles=cycles,reps=reps)
    if len(list(csv.DictReader(io.StringIO(raw))))!=48*cycles:
        raise ValueError('missing rounds')
    path.write_text(raw)
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(seed,quiet,before,after,flush=True)
    report([path])


def report(paths):
    data=[]
    for path in paths:
        with path.open() as f:
            data.extend(csv.DictReader(f))
    last="tiled" if "tiled" in data[0] else "ans"
    for rows in ['1','2']:
        subset=[r for r in data if r['rows']==rows]
        print(f'rows={rows} n={len(subset)} median us',
              *(f'{k}={statistics.median(float(r[k]) for r in subset):.3f}' for k in (*NAMES[:3],last)))
        for a,b in [('stock','fixed'),('stock','packed'),('fixed','packed'),('stock',last),(last,'packed')]:
            gains=[100*(1-float(r[b])/float(r[a])) for r in subset]
            print(f'{a}->{b} paired time saved (%) Q1/median/Q3',
                  *(round(t,3) for t in statistics.quantiles(gains,n=4,method='inclusive')),
                  'wins',sum(g>0 for g in gains),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path)
    p.add_argument('--splash',type=Path,default=HERE.parents[2]/'splash')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[41,107,251])
    p.add_argument('--cycles',type=int,default=1)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--wait',type=int,default=45)
    p.add_argument('--control',action='store_true',help='Replace timed rANS with uncompressed tiled scales')
    a=p.parse_args()
    if a.model:
        a.out.mkdir(parents=True,exist_ok=True)
        offsets=get_offsets(a.model)
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp,a.splash.resolve())
            for seed in a.seeds:
                measure(tmp,a.model.resolve(),offsets,seed,a.cycles,a.reps,a.wait,a.out,a.control)
    report([a.out/f'seed{s}.csv' for s in a.seeds])
