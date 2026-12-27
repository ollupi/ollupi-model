"""Compare raw full-vocabulary logits of the same teacher-forced windows on this Qwen4 build."""
from array import array
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tokenizers import Tokenizer

TEXT = """请用一个能在教室里完成的实验解释月球自转。先让一名学生站在中央，另一名学生面对他绕行一圈，观察自己的朝向。
Write a function to merge overlapping intervals. Start by sorting them.
def merge(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result
""" + " ".join(map(str, range(1, 90)))
WINDOWS = [(48, 32), (112, 40), (176, 32)]
VOCAB = 248320

def compare(path, end, n):
    a = (path / f"out-{end}.f32").read_bytes()
    b = (path / f"out-packed-{end}.f32").read_bytes()
    if len(a) != (n + 1) * VOCAB * 4 or len(a) != len(b):
        raise ValueError("unexpected logits size")
    x, y = memoryview(a).cast("f"), memoryview(b).cast("f")
    if not all(map(math.isfinite, x)) or not all(map(math.isfinite, y)):
        raise ValueError("nonfinite logits")
    count = 0 if a == b else sum(i != j for i,j in zip(memoryview(a).cast('I'), memoryview(b).cast('I')))
    return dict(end=end, decode_rows=n, values=len(x), bitwise_mismatches=count,
                base_sha256=hashlib.sha256(a).hexdigest(), packed_sha256=hashlib.sha256(b).hexdigest())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    if sys.byteorder != "little":
        raise ValueError("little-endian only")
    args.folder.mkdir()
    tok = Tokenizer.from_file(str(args.model / 'tokenizer/tokenizer.json'))
    ids = array('I', tok.encode(TEXT, add_special_tokens=False).ids)
    if len(ids) <= WINDOWS[-1][0]:
        raise ValueError("not enough input ids")
    tokens = args.folder / 'input.bin'
    tokens.write_bytes(ids.tobytes())
    cmd = ['build/engine-tests/teacher-logits', 'build/splash.metallib', str(args.model),
           str(tokens), str(args.folder/'out'), '--kv-format', 'nvfp4', '--expert-memory', '10G']
    for end, n in WINDOWS:
        cmd += ['--window', f'{end}:{n}']
    log = args.folder / 'teacher.log'
    with log.open('wb') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, Q8_COMPARE='1'), check=True)
    text = log.read_text()
    audit = [list(map(int, m)) for m in re.findall(
        r'mode=(\d+) column=(\d+) matrix=(\d+) embed=(\d+) changed=(\d+) other=(\d+)', text)]
    if len(audit) != len(WINDOWS)*2:
        raise ValueError('missing counters')
    for i,(mode,col,mat,emb,changed,other) in enumerate(audit):
        if mode!=i%2 or not mat or other or changed!=mode*(col+mat+emb):
            raise ValueError(audit)
    checks = [compare(args.folder,end,n) for end,n in WINDOWS]
    print(json.dumps(dict(vocabulary=VOCAB, input_sha256=hashlib.sha256(ids).hexdigest(),
                          modes=audit, windows=checks), indent=2))
    if any(x['bitwise_mismatches'] for x in checks):
        raise SystemExit('logits differ')

if __name__ == '__main__':
    main()
