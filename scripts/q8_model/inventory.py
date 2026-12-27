"""Lossless Q8_0 scale cardinalities in Qwen4 GGUF, including non-projection tensors."""
import argparse
from array import array
import csv
import fcntl
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from weight_entropy.scan import directory

def scan(path):
    with path.open('rb') as f:
        entries=list(directory(f))
        if hasattr(fcntl,'F_NOCACHE'):
            fcntl.fcntl(f,fcntl.F_NOCACHE,1)
        for r in entries:
            if r['kind']!=8:
                continue
            f.seek(r['offset'])
            n=r['size']//34
            scales=set()
            for i in range(0,n,131072):
                size=min(n-i,131072)*34
                data=f.read(size)
                if len(data)!=size:
                    raise EOFError(r)
                scales.update(array('H',data)[::17])
            yield r['name'],r['dims'][0],r['dims'][1],n,len(scales),(len(scales)-1).bit_length()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+',type=Path)
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['tensor','K','N','blocks','scales','bits'])
    for path in p.parse_args().files:
        w.writerows(scan(path))
