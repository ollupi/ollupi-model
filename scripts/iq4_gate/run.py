"""Compile an isolated Splash column-path microbenchmark. Only read the requested GGUF tensors."""
import argparse
import csv
import http.client
import json
import mmap
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_info import read_string, read_value

COMMIT = "4250b8664936b2cfb21d556bea517c9dfe1961a8"


def offsets(path, layer):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, version, tensors, fields = struct.unpack_from("<4sIQQ", data)
        if (magic, version) != (b"GGUF", 3):
            raise ValueError("Expected GGUF v3")
        pos, alignment = 24, 32
        for _ in range(fields):
            name, pos = read_string(data, pos)
            kind, = struct.unpack_from("<I", data, pos)
            value, pos = read_value(data, pos + 4, kind)
            if name == "general.alignment":
                alignment = value
        found = {}
        for _ in range(tensors):
            name, pos = read_string(data, pos)
            n, = struct.unpack_from("<I", data, pos)
            dims = struct.unpack_from(f"<{n}Q", data, pos + 4)
            kind, offset = struct.unpack_from("<IQ", data, pos + 4 + n*8)
            pos += 16 + n*8
            for part in ("gate", "up"):
                if name == f"blk.{layer}.ffn_{part}_exps.weight":
                    if kind != 23 or dims != (2048, 512, 256):
                        raise ValueError((name, kind, dims))
                    found[part] = offset
        base = (pos + alignment - 1) // alignment * alignment
        return {part: (path, base + off) for part, off in found.items()}


def build(folder, splash):
    def run(*args):
        subprocess.run(args, cwd=folder, check=True)
    # No checkout or modification of the user's Splash tree.
    for subdir in ("abi", "kernels/common"):
        rel = "runtime/metal/" + subdir
        archive = subprocess.check_output(["git", "-C", splash, "archive", COMMIT, rel])
        subprocess.run(["tar", "-xf", "-"], input=archive, cwd=folder, check=True)
    # MSL has no inheritance. Clone the format under a second name in this
    # temporary tree so only the direct-read variant specializes dequant_chunk.
    fmt = folder / "runtime/metal/kernels/common/quant_formats.h"
    text = fmt.read_text()
    struct_def = re.search(r"struct FmtIQ4XS \{.*?\n\};", text, re.S)[0]
    fmt.write_text(text.replace(struct_def, struct_def + "\n" + struct_def.replace("FmtIQ4XS", "DirectIQ4")))
    header = (folder / "runtime/metal/abi/QuantTables.h").read_text()
    values = re.search(r"kIQ4NLValues\[16\]\s*=\s*\{([^}]+)", header)[1]
    book = list(map(int, values.split(",")))
    pairs = [f"half2({book[i & 15]}, {book[i >> 4]})" for i in range(256)]
    (folder / "pairs.h").write_text("constant half2 pairs[256] = {\n" + ",\n".join(pairs) + "};\n")
    run("xcrun", "metal", "-std=metal4.0", "-O3", "-mmacosx-version-min=26.4",
        "-Iruntime", "-I.", "-c", HERE/"gate.metal", "-o", "gate.air")
    run("xcrun", "metallib", "gate.air", "-o", "gate.metallib")
    run("xcrun", "clang++", "-std=c++20", "-fobjc-arc", "-O3", "-Iruntime",
        "-framework", "Metal", "-framework", "Foundation", HERE/"gate.mm", "-o", "bench")


def activity():
    conn = http.client.HTTPConnection("127.0.0.1", 9931, timeout=4)
    try:
        conn.request("GET", "/status")
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(res.status)
        data = json.load(res)
        return (data["instance"]["id"], {
            "active": len(data["active_requests"]),
            "submitted": data["requests"]["submitted"],
            "thermal": data["thermal_state"],
            "pressure": data["memory_pressure"],
        })
    finally:
        conn.close()


def measure(tmp, params, args):
    before = None
    if args.wait_idle:
        deadline = time.monotonic() + args.wait_idle
        while True:
            try:
                instance, before = activity()
                if not before["active"]:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if time.monotonic() >= deadline:
                sys.exit("No idle window. No GPU experiment started.")
            time.sleep(2)
    bench = subprocess.run(["./bench", *params, str(args.seed)], cwd=tmp,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(bench.stderr.decode(), end="", file=sys.stderr)
    bench.check_returncode()
    raw = bench.stdout
    if before:
        try:
            new_instance, after = activity()
        except (OSError, http.client.HTTPException):
            new_instance, after = None, None
        quiet = (after is not None and instance == new_instance and not after["active"]
                 and before["submitted"] == after["submitted"])
        record = dict(layer=args.layer, seed=args.seed, commit=COMMIT, before=before, after=after,
                      checks=bench.stderr.decode().splitlines(), no_new_splash_requests=quiet)
        print(record)
        with args.out.with_suffix(".json").open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    return raw


def report(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for size in ("1", "2"):
        selected = [r for r in rows if r["rows"] == size]
        times = [statistics.median(float(r[k]) for r in selected) for k in ("stock", "copy", "direct")]
        print(f"{size} rows, n={len(selected)}, median us (stock/copy/direct)", *[round(t, 3) for t in times])
        for k in ("copy", "direct"):
            gains = [100*(1 - float(r[k])/float(r["stock"])) for r in selected]
            q = statistics.quantiles(gains, n=4, method="inclusive")
            print(f"  {k} paired time reduction % Q1/median/Q3", *[round(t, 2) for t in q],
                  "wins", sum(g > 0 for g in gains))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splash", type=Path, default=Path("../splash"))
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--wait-idle", type=int, default=0, help="Wait up to N seconds for Splash on 9931")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", type=Path, nargs="*")
    args = ap.parse_args()
    if args.files:
        if args.out.exists() or (args.wait_idle and args.out.with_suffix(".json").exists()):
            ap.error("Use a new output path to preserve previous runs")
        positions = {}
        for file in args.files:
            positions.update(offsets(file.resolve(), args.layer))
        params = [str(v) for part in ("gate", "up") for v in positions[part]]
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), args.splash.resolve())
            raw = measure(tmp, params, args)
        with args.out.open("xb") as f:
            f.write(raw)
    report(args.out)
