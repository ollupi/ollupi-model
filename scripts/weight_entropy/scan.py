"""Scan v6 Qwen4 GGUF tensors. Only read weights, never create a model copy."""
import argparse
import fcntl
import json
import math
import mmap
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from decode_cost import FORMATS
from gguf_info import read_string, read_value


def directory(f):
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, version, count, fields = struct.unpack_from('<4sIQQ', data)
        if (magic, version) != (b'GGUF', 3):
            raise ValueError('Expected GGUF v3')
        pos, align = 24, 32
        for _ in range(fields):
            name, pos = read_string(data, pos)
            kind, = struct.unpack_from('<I', data, pos)
            val, pos = read_value(data, pos+4, kind)
            if name == 'general.alignment':
                align = val
        entries = []
        for _ in range(count):
            name, pos = read_string(data, pos)
            n, = struct.unpack_from('<I', data, pos)
            dims = struct.unpack_from(f'<{n}Q', data, pos+4)
            kind, off = struct.unpack_from('<IQ', data, pos+4+8*n)
            pos += 16+8*n
            block, size = FORMATS[kind]
            if dims[0] % block:
                raise ValueError(name)
            entries.append((off, name, dims, kind, math.prod(dims)//block*size))
        base = (pos+align-1)//align*align
        end = base
        for off, name, dims, kind, size in sorted(entries):
            if base+off < end or base+off+size > len(data):
                raise ValueError(name)
            end = base+off+size
            yield dict(name=name, dims=dims, kind=kind, offset=base+off, size=size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='+', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample', action='store_true', help='Run the separate round-trip experiment')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'scan'
        flags = ['-I/opt/homebrew/include','-L/opt/homebrew/lib','-lzstd'] if args.sample else []
        src = HERE/('sample.cpp' if args.sample else 'entropy.cpp')
        subprocess.run(['clang++','-O3','-std=c++17','-Wall','-Wextra',str(src),*flags,'-o',exe],check=True)
        results = {}
        for path in args.files:
            with path.open('rb') as f:
                rows = list(directory(f))
                if hasattr(fcntl, 'F_NOCACHE') and not args.sample:
                    fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
                request = ''.join(f"{r['offset']} {r['size']} {r['kind']}\n" for r in rows)
                lines = subprocess.check_output([exe,str(f.fileno())],input=request,text=True,
                                                pass_fds=(f.fileno(),)).splitlines()
                for r, line in zip(rows, lines, strict=True):
                    name = r.pop('name')
                    if name in results:
                        raise ValueError(name)
                    results[name] = {**r, **json.loads(line)}
                print(path.name, len(rows), 'tensors', file=sys.stderr)
        if len(results) != 912:
            raise ValueError('Expected both v6 shards')
        args.output.write_text(json.dumps(results, separators=(',',':')).replace('},"blk.', '},\n"blk.')+'\n')


if __name__ == '__main__':
    main()
