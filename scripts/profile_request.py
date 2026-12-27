"""Run a fixed, greedy HTTP/SSE workload against a private Splash build only."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request

from splash_profile import CLIENT, snapshot

PROMPT = "Copy this sequence exactly, without any explanations or extra formatting:\n" + " ".join(map(str, range(1, 33)))


def status(port):
    with CLIENT.open(f"http://127.0.0.1:{port}/status", timeout=10) as f:
        return json.load(f)


def check_daily():
    try:
        s = status(9931)
    except URLError as e:
        if isinstance(e.reason, ConnectionRefusedError):
            return
        raise
    if s["active_requests"] or not s["weights"]["released"] or s["weights"]["restoring"]:
        raise RuntimeError("9931 still holds the model or is serving a request")


def now():
    # CLOCK_UPTIME_RAW, shared with MetalBackend on macOS. Python 3.9's
    # monotonic epoch on macOS can be local to a process.
    return time.clock_gettime_ns(8) / 1e9


def request(args):
    before = snapshot(args)
    body = dict(model="qwen4", messages=[dict(role="user", content=PROMPT)], temperature=0,
                reasoning_effort="none", max_tokens=args.tokens, stream=True,
                stream_options={"include_usage": True})
    req = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                  data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    chunks, usage, finish, done = [], None, None, False
    start = now()
    with CLIENT.open(req, timeout=240) as f:
        for line in f:
            arrival = now()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    chunks.append([arrival, content])
                finish = choice.get("finish_reason") or finish
    if not (done and usage and chunks and finish):
        raise RuntimeError("incomplete SSE response")
    after = snapshot(args)
    for _ in range(10):
        if after["latency"]["http_request"][0] > before["latency"]["http_request"][0]:
            break
        time.sleep(.02)
        after = snapshot(args)
    return dict(before=before, after=after, payload=body, start=start, chunks=chunks, done=arrival,
                usage=usage, finish=finish)


def run(args):
    check_daily()
    if args.port == 9931 or not args.port:
        raise ValueError("Choose a private port")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    output = args.output.resolve()
    output.mkdir()
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               SPLASH_DATA_DIR=str(output / "cache"))
    for k in ("OLLUPI_PLAIN", "OLLUPI_TRACE", "OLLUPI_FRONT"):
        env.pop(k, None)
    if args.plain:
        env["OLLUPI_PLAIN"] = "1"
    if args.trace:
        env.update(OLLUPI_TRACE=str(output / "native.csv"), OLLUPI_FRONT=str(output / "front.csv"))
    cmd = [sys.executable, "-s", "-u", "-m", "server.server", str(args.model.resolve()),
           "--model", "local/qwen4", "--served-model-name", "qwen4", "--host", "127.0.0.1",
           "--port", str(args.port), "--binary", str(args.source.resolve() / "build/splash"),
           "--max-concurrent-requests", "1", "--max-context", "4K", "--max-memory", args.memory,
           "--kv-format", "nvfp4", "--ple-file-cache", "off", "--max-cache-disk", "0"]
    with (output / "server.log").open("x") as log:
        proc = subprocess.Popen(cmd, cwd=args.source, env=env, stdout=log, stderr=log, start_new_session=True)
        args.front = proc.pid
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"Check {log.name}")
                try:
                    if status(args.port)["ready"]:
                        break
                except URLError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("startup")
            args.engine = int(subprocess.check_output(["pgrep", "-P", str(proc.pid), "-x", "splash"]))
            for i in range(args.repeats + 1):
                check_daily()
                raw = request(args)
                raw.update(plain=args.plain, trace=args.trace, memory=args.memory, warmup=i == 0)
                (output / f"{i}.json").write_text(json.dumps(raw, indent=2))
                print(i, raw["usage"], round(raw["done"] - raw["start"], 3),
                      repr("".join(x[1] for x in raw["chunks"])), flush=True)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path, help="prepared text-only Splash directory")
    p.add_argument("output", type=Path)
    p.add_argument("--disk", required=True)
    p.add_argument("--port", type=int, default=19938)
    p.add_argument("--memory", default="16G")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--trace", action="store_true")
    run(p.parse_args())
