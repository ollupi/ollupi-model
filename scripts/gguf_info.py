#!/usr/bin/env python3
"""读 GGUF 文件头里的元数据，算 KV cache 占用。

用法: python3 scripts/gguf_info.py <file.gguf> [n_ctx]
只读文件开头，不会把整个 30GB 读进来。
"""

import struct
import sys

SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
           5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def read_string(buf, pos):
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return buf[pos:pos + n].decode("utf-8", "replace"), pos + n


def read_value(buf, pos, kind):
    if kind == 8:
        return read_string(buf, pos)
    if kind == 9:
        (elem,) = struct.unpack_from("<I", buf, pos)
        (count,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12
        out = []
        for _ in range(count):
            value, pos = read_value(buf, pos, elem) if elem != 8 else read_string(buf, pos)
            out.append(value)
        return out, pos
    fmt, size = SCALARS[kind]
    return struct.unpack_from(fmt, buf, pos)[0], pos + size


def main():
    path = sys.argv[1]
    want_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else None
    with open(path, "rb") as f:
        head = f.read(24)
        assert head[:4] == b"GGUF", "not a GGUF file"
        version, = struct.unpack_from("<I", head, 4)
        (n_tensors,) = struct.unpack_from("<Q", head, 8)
        (n_kv,) = struct.unpack_from("<Q", head, 16)
        buf = head + f.read(64 << 20)
    pos = 24
    meta = {}
    for _ in range(n_kv):
        key, pos = read_string(buf, pos)
        (kind,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        value, pos = read_value(buf, pos, kind)
        meta[key] = value

    arch = meta.get("general.architecture", "?")
    name = meta.get("general.name", "?")
    blocks = meta.get(f"{arch}.block_count")
    heads = meta.get(f"{arch}.attention.head_count")
    kv_heads = meta.get(f"{arch}.attention.head_count_kv")
    embd = meta.get(f"{arch}.embedding_length")
    key_len = meta.get(f"{arch}.attention.key_length")
    val_len = meta.get(f"{arch}.attention.value_length")
    ctx_train = meta.get(f"{arch}.context_length")

    print(f"file      {path}")
    print(f"arch      {arch}   name={name}   gguf v{version}   tensors={n_tensors}")
    print(f"layers={blocks}  heads={heads}  kv_heads={kv_heads}  embd={embd}")
    print(f"key_len={key_len}  value_len={val_len}  context_train={ctx_train}")

    if kv_heads is None:
        return
    if isinstance(kv_heads, list):
        per_layer = list(kv_heads)
    else:
        per_layer = [kv_heads] * blocks
    head_dim = key_len or (embd // heads)
    val_dim = val_len or head_dim
    if want_ctx:
        total = sum(want_ctx * h * (head_dim + val_dim) * 2 for h in per_layer)  # f16
        print(f"\nKV cache @ {want_ctx} ctx (f16): {total / 2**30:.2f} GiB "
              f"({total / want_ctx / 1024:.1f} KiB per token)")


if __name__ == "__main__":
    main()
