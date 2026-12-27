"""Local single-request experiment. Pass a private server's Q8_MODE_FILE directory."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import URLError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from splash_pr_ab import ask,read_status,user

PROMPTS={
 'copy':'Copy this sequence exactly, with spaces and no introduction.\n'+' '.join(map(str,range(1,160))),
 'code':'Write a Python function to merge overlapping intervals. Include unit tests. Return only Python code.',
 'zh':'用中文写一篇约六百字的科普文章，给中学生解释为什么月亮总是同一面朝向地球。先从一个可以在教室里完成的实验讲起。',
}
LOG=re.compile(r'Q8RUN id=(\d+) mode=(\d+) prev_col=(\d+) prev_mat=(\d+) prev_embed=(\d+) prev_changed=(\d+) prev_other=(\d+)')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--port',type=int,default=19938)
    p.add_argument('--pairs',type=int,default=8)
    p.add_argument('--limit',type=int,default=96)
    p.add_argument('--mode',type=int,choices=[1,2],default=1)
    p.add_argument('--warm',type=int,default=2)
    p.add_argument('--group-task',action='store_true',
                   help='finish all pairs of one task before switching, with full-length warmup')
    args=p.parse_args()
    url=f'http://127.0.0.1:{args.port}'
    path=args.folder/'mode'
    log=args.folder/'server.log'
    if not path.exists() or args.port==9931:
        raise ValueError('Use the private server')
    deadline=time.monotonic()+300
    while True:
        try:
            if read_status(url)['ready']:
                break
        except (URLError,TimeoutError):
            pass
        if time.monotonic()>deadline:
            raise TimeoutError('Private server not ready')
        time.sleep(1)
    def events():
        return [tuple(map(int,m.groups())) for m in LOG.finditer(log.read_text(errors='replace'))]
    start=len(events())
    records=[]
    def send(mode,task,block,limit):
        path.write_text(str(mode)+'\n')
        label=f'{block}-{task}-{mode}'
        _,r=ask(url,[user(PROMPTS[task])],limit,label)
        ev=events()
        if len(ev)!=start+len(records)+1 or ev[-1][1]!=mode:
            raise ValueError(('unverified mode',ev[-2:]))
        r.update(task=task,block=block,mode=mode,id=ev[-1][0])
        records.append(r)
        print(label,r['id'],r['text_sha256'][:8],r['completion'],
              round(r['metrics']['request_latency']['stream_tokens_per_second'],2),
              r['metrics']['speculation']['cycles'],ev[-1][2:],flush=True)
        if len(records)>1:
            prev=records[-2]
            col,mat,emb,changed,other=ev[-1][2:]
            if not col+mat or changed!=[0,col+mat+emb,col][prev['mode']]:
                raise ValueError(('dispatch audit failed',prev['id'],ev[-1]))
            prev.update(column=col,matrix=mat,embed=emb,changed=changed,other=other)
            f.write(json.dumps(prev,ensure_ascii=False)+'\n')
            f.flush()
    with args.output.open('x') as f:
        groups=[[key] for key in PROMPTS] if args.group_task else [list(PROMPTS)]
        for tasks in groups:
            for i in range(-args.warm,args.pairs):
                for m in ([0,args.mode] if i%2==0 else [args.mode,0]):
                    for key in tasks:
                        length=args.limit if i>=0 or args.group_task else min(args.limit,64)
                        send(m,key,i,length)
        send(0,'copy',-99,12)

if __name__=='__main__':
    main()
