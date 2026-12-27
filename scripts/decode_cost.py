#!/usr/bin/env python3
"""Single-row text decode model for Qwen4-35B-A3B UD-Q4_K_XL and v6 AD-IQ4_XS.
Read only GGUF directories. No inference or memory benchmarking.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import mmap
from pathlib import Path
import re
import struct

from gguf_info import read_string, read_value

# ggml type -> elements, stored bytes. Q6_K gains two padding bytes in Metal.
FORMATS = {0:(1,4), 1:(1,2), 3:(32,20), 8:(32,34), 12:(256,144), 13:(256,176),
           14:(256,210), 20:(32,18), 23:(256,136), 30:(1,2)}


def directory(path):
    with path.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, version, count, fields = struct.unpack_from('<4sIQQ', data)
        if magic != b'GGUF' or version != 3:
            raise ValueError('Expected GGUF v3')
        pos = 24
        for _ in range(fields):
            _, pos = read_string(data, pos)
            kind, = struct.unpack_from('<I', data, pos)
            _, pos = read_value(data, pos+4, kind)
        for _ in range(count):
            name, pos = read_string(data, pos)
            n, = struct.unpack_from('<I', data, pos)
            dims = struct.unpack_from('<'+'Q'*n, data, pos+4)
            kind, = struct.unpack_from('<I', data, pos+4+n*8)
            pos += 16+n*8
            yield name, dims, kind


def scan(files, lora):
    # Group identical tensor shapes and types, keeping no tokenizer or path data.
    groups = Counter()
    for prefix, paths, expected in [('', files, 912), ('adapter.', [lora] if lora else [], 244)]:
        if not paths:
            continue
        entries = {name:(shape, kind) for path in paths for name, shape, kind in directory(path)}
        if len(entries) != expected:
            raise ValueError(f'Expected {expected} distinct tensors, got {len(entries)}')
        for name, (shape, kind) in entries.items():
            if name.startswith('blk.40.'):  # Extra next-token predictor, not a target layer
                continue
            key = re.sub(r'^blk\.\d+\.', '', name)
            groups[prefix+key, shape, kind] += 1
    return [list(key)+[n] for key, n in sorted(groups.items())]


def estimate(tensors, length, bandwidth):
    # length includes the current position. A single query, one path, no drafts.
    if not 1 <= length <= 1048576 or bandwidth <= 0:
        raise ValueError('Invalid context or bandwidth')
    blocks, tail = divmod(length, 4)
    sparse = blocks > 512
    attended = 4*min(blocks, 512)+tail
    groups = defaultdict(lambda: dict(read=0, write=0, flops=0))

    def add(group, read, flops=0, write=0):
        groups[group]['read'] += read
        groups[group]['write'] += write
        groups[group]['flops'] += flops

    stored = 0
    for name, shape, kind, count in tensors:
        n = count*math.prod(shape)
        block, size = FORMATS[kind]
        if n % block:
            raise ValueError(name)
        if not name.startswith('adapter.'):
            stored += n//block*size
        if '_exps.' in name:
            assert shape[-1] == 256
            n = n//256*8
        if name.startswith('adapter.'):
            if name == 'adapter.token_embd.weight.lora_a':
                n = 1
            add('lora', n*2, 2*n)  # logical BF16 entries, no rank padding
            continue
        if name in ('token_embd.weight','per_layer_token_embd.weight'):
            rows = 1 if name == 'token_embd.weight' else 16
            add('lookup', rows*shape[0]//block*size)
            continue
        if not sparse and name in ('indexer.q_proj.weight','indexer.q_norm.weight'):
            continue
        if name.startswith('ffn_'):
            group = 'routed' if '_exps.' in name else 'shared_router'
        elif name.startswith(('hc_', 'output_hc')):
            group = 'hyper'
        elif name.startswith(('ssm_', 'attn_qkv_gate')):
            group = 'gdn'
        elif name.startswith(('attn_', 'indexer.')):
            group = 'attention'
        elif name.startswith('ple_'):
            group = 'ple'
        elif name == 'output.weight':
            group = 'head'
        else:
            raise ValueError(name)
        read = n//block*(212 if kind == 14 else size)
        if 'down_inject' in name:
            read += count*8192*4*(4*32-34)//32  # last four rows widen Q8_0 -> F32
        if name in ('ssm_conv1d.weight','ssm_dt.bias'):
            read = 2*n
        if name == 'ple_conv1d.weight':
            read = 4*n
        mac = len(shape) >= 2 or name == 'ffn_gate_inp_shexp.weight'
        add(group, read, 2*n if mac else 0)

    # Arithmetic model, not hardware counters. One steady-state pending row
    # folded (5 ops/cell), current update (5), query dot (2).
    cells = 30*32*128*128
    add('gdn_state', 4*cells, 12*cells, 4*cells)
    history = 30*3*8192*2
    add('gdn_history', history, write=history)
    # 10 layers, two KV heads, 256 dims, K and V, 9 bytes per 16 NVFP4 elements.
    kv = 10*2*256*2*9//16
    add('kv_attention', kv*attended, 4*10*16*256*attended, kv)
    if sparse:
        add('qsa_scores', 10*blocks*128*2, 2*10*blocks*4*128)
    add('qsa_index_write', 0, write=10*128*2 if tail == 0 else 0)
    total = {k:sum(g[k] for g in groups.values()) for k in ('read','write','flops')}
    traffic = total['read']+total['write']
    return dict(length=length, attended=attended, target_gguf_bytes=stored,
                groups=dict(groups), **total, traffic=traffic,
                bandwidth_GB_s=bandwidth, tokens_s=bandwidth*1e9/traffic)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', type=Path, nargs='*', help='Both target GGUF shards')
    p.add_argument('--lora', type=Path, help='Local rank-one adapter')
    p.add_argument('--inventory', type=Path, help='Read saved tensor groups instead of GGUF')
    p.add_argument('--save-inventory', type=Path)
    p.add_argument('--bandwidth', type=float, default=170)
    p.add_argument('--lengths', type=int, nargs='+', default=[512,2048,8192,32768,131072])
    args = p.parse_args()
    if bool(args.files) == bool(args.inventory) or (args.inventory and args.lora):
        p.error('Supply GGUF shards with optional --lora, or --inventory alone')
    tensors = json.loads(args.inventory.read_text()) if args.inventory else scan(args.files, args.lora)
    if args.save_inventory:
        args.save_inventory.write_text(json.dumps(tensors).replace('], ["', '],\n ["')+'\n')
    print(json.dumps([estimate(tensors, n, args.bandwidth) for n in args.lengths], indent=2))
