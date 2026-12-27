"""Collect numeric Splash counters locally, without changing server settings."""
import argparse
import ctypes
import json
import re
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

CLIENT = build_opener(ProxyHandler({}))
PHASES = ("prefill", "decode")


def process(pid):
    # macOS sys/resource.h, rusage_info_v2. CPU durations are Mach ticks.
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    scale = (ctypes.c_uint32 * 2)()
    info = (ctypes.c_uint64 * 20)()
    if lib.mach_timebase_info(ctypes.byref(scale)) or lib.proc_pid_rusage(pid, 2, ctypes.byref(info)):
        raise OSError(f"Cannot read usage of pid {pid}")
    ms = scale[0] / scale[1] / 1e6
    return dict(start=info[10], user_ms=info[2]*ms, sys_ms=info[3]*ms, read_bytes=info[18])


def drive(name):
    raw = subprocess.check_output(["ioreg", "-rd2", "-c", "IOBlockStorageDriver", "-l", "-w0"], text=True)
    for group in raw.split('"Statistics" = ')[1:]:
        if f'"BSD Name" = "{name}"' in group:
            return int(re.search(r'"Bytes \(Read\)"=(\d+)', group).group(1))
    raise ValueError(f"Physical device {name} not found")


def select(s):
    m = s["metrics"]
    out = dict(requests=s["requests"], pressure=s["memory_pressure"], released=s["weights"]["released"],
               slots=s["streamed_experts"]["slots"], active=[
                   {k: r[k] for k in ("id", "phase", "age_ms", "prompt_tokens", "prompt_processed", "generated_tokens")}
                   for r in s["active_requests"]])
    for k in ("prefill_input_tokens", "decode_output_tokens", "drafted_tokens", "accepted_draft_tokens"):
        out[k] = m[k]
    out["latency"] = {k: [v["count"], v["sum"]] for k, v in s["latency"].items()}
    out["ttft_parts_ms"] = {k: v["total"] for k, v in m["ttft_parts_ms"].items()}
    out["cache_read"] = s["disk"]["read_bytes"]
    out["ple_read"] = s["streamed_table"]["read_bytes"]
    for p in PHASES:
        e = s["streamed_experts"][p]
        row = {k: e[k] for k in ("loads", "routed", "read", "read_bytes", "prefetched", "read_ahead")}
        row.update({k: v["total"] for k, v in e["host_steps"].items()})
        row["steps"] = e["host_steps"]["work_ms"]["samples"]
        row["ple_ms"] = s["streamed_table"][p]["stage_ms"]["total"]
        row["batches"] = s["scheduler"][p + "_batches"]
        for k in ("total_wall_ms", "total_gpu_ms"):
            row[k] = s["model_timing"][p][k]
        out[p] = row
    return out


def snapshot(args):
    start = time.monotonic()
    with CLIENT.open(f"http://127.0.0.1:{args.port}/status", timeout=20) as f:
        out = select(json.load(f))
    out.update(front=process(args.front), engine=process(args.engine), device=drive(args.disk),
               sent=start, t=time.monotonic())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--port", type=int, default=9931)
    parser.add_argument("--front", type=int, required=True)
    parser.add_argument("--engine", type=int, required=True)
    parser.add_argument("--disk", required=True)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--interval", type=float, default=1)
    args = parser.parse_args()
    end = time.monotonic() + args.seconds
    with open(args.file, "x") as f:
        while time.monotonic() < end:
            try:
                print(json.dumps(snapshot(args), separators=(",", ":")), file=f, flush=True)
            except TimeoutError:
                pass
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
