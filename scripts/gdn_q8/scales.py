"""Check per-tensor lossless dictionary width for all 30 GDN QKV/Gate projections."""
from array import array
import argparse
import csv
import fcntl
from pathlib import Path
import sys

from run import get_offsets, directory


def inventory(path):
    get_offsets(path)
    with path.open('rb') as f:
        entries = [r for r in directory(f) if r['name'].endswith('.attn_qkv_gate.weight')
                   and not r['name'].startswith('blk.40.')]
        if len(entries) != 30:
            raise ValueError('Expected 30 target GDN layers')
        if hasattr(fcntl,'F_NOCACHE'):
            fcntl.fcntl(f,fcntl.F_NOCACHE,1)
        for row in entries:
            if row['kind'] != 8 or row['dims'] != (2048,12288):
                raise ValueError(row)
            f.seek(row['offset'])
            scales = set()
            for _ in range(12):
                data = f.read(65536*34)
                if len(data) != 65536*34:
                    raise EOFError(row)
                scales.update(array('H',data)[::17])
            yield row['name'],len(scales),(len(scales)-1).bit_length()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['tensor','unique_scales','bits'])
    writer.writerows(inventory(p.parse_args().model))
