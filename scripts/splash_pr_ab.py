"""Paired local Qwen4 tests on an isolated Splash build, one request at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, build_opener, ProxyHandler

CLIENT = build_opener(ProxyHandler({}))


def read_status(url):
    with CLIENT.open(url + "/status", timeout=10) as response:
        return json.load(response)


def ask(url, messages, limit, label):
    body = dict(model="qwen4", messages=messages, temperature=0, reasoning_effort="none",
                max_tokens=limit, stream=True, stream_options={"include_usage": True})
    req = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    before = read_status(url)
    chunks, usage, metrics, first, finish, done = [], {}, {}, None, None, False
    start = time.monotonic()
    with CLIENT.open(req, timeout=300) as f:
        for line in f:
            at = time.monotonic()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            metrics = event.get("metrics") or metrics
            for choice in event.get("choices") or []:
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text:
                    first = first or at
                    chunks.append(text)
                finish = choice.get("finish_reason") or finish
    if not (done and usage and metrics and first and finish):
        raise RuntimeError(f"incomplete response {finish=} {usage=} {metrics=}")
    end = at
    after = read_status(url)
    if after["requests"]["submitted"] != before["requests"]["submitted"] + 1:
        raise RuntimeError("unexpected concurrent request")
    reply = "".join(chunks)
    row = dict(label=label, limit=limit, finish=finish, prompt=usage["prompt_tokens"],
               completion=usage["completion_tokens"], text_sha256=hashlib.sha256(reply.encode()).hexdigest(),
               ttft_ms=1000*(first-start), wall_ms=1000*(end-start), metrics=metrics,
               thermal=after["thermal_state"], pressure=after["memory_pressure"],
               slots=after["streamed_experts"]["slots"])
    for phase in ("decode", "prefill"):
        def increment(key, field):
            return after[key][phase][field] - before[key][phase][field]
        row[phase+"_gpu_ms"] = increment("model_timing", "total_gpu_ms")
        row[phase+"_read_bytes"] = increment("streamed_experts", "read_bytes")
    return reply, row


def user(text):
    return {"role": "user", "content": text}


def suite(url, output, mode, repeats, steady):
    def send(msgs, length, label):
        text, row = ask(url, msgs, length, label)
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
        print(label, row["completion"], round(row["ttft_ms"]), round(row["wall_ms"]),
              row["text_sha256"][:10], row["metrics"]["cache"]["matched_tokens"],
              row["thermal"], row["pressure"], flush=True)
        return text

    seq = " ".join(map(str, range(1, 160)))
    copy = "Copy this sequence exactly, with spaces and no introduction.\n" + seq
    code = "Write a Python function to merge overlapping intervals. Include unit tests. Return only Python code."
    send([user("Warm up. " + copy)], 48, "warmup")
    if mode in ("full", "decode", "pilot"):
        for i in range(repeats+1):
            for kind, prompt in (("copy", copy), ("code", code)):
                send([user(prompt)], 128, f"{kind}-{i}")
    for i in range(steady):
        send([user(copy)], 128, f"hotcopy-{i}")
        send([user(code)], 128, f"hotcode-{i}")
    if mode in ("full", "prefill"):
        for i in range(repeats):
            data = "".join(f"Group {i} item {j} has value {(j*29+i)%7919}.\n" for j in range(145))
            send([user(data + "Return the value of the last item. Only output the number.")], 12, f"long-{i}")
    if mode in ("full", "reply"):
        for i in range(repeats):
            msg = [user(f"Test case {i}. " + copy)]
            text = send(msg, 192, f"initial-{i}")
            reply = text if i % 2 == 0 else text[:-12] + " (edited)"
            send(msg + [{"role": "assistant", "content": reply}, user("What is the first number? Just the number.")],
                 12, f"follow-{i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("python", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--port", type=int, default=19938)
    p.add_argument("--memory")
    p.add_argument("--verify", default="auto")
    p.add_argument("--mode", choices=["pilot", "full", "reply", "prefill", "decode"], default="full")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--steady", type=int, default=0)
    args = p.parse_args()
    if args.port == 9931:
        p.error("use a private port")
    for port in (9931, args.port):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} busy")
    src, dest = args.source.resolve(), args.output.resolve()
    dest.mkdir()
    url = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, PYTHONPATH=str(src), HF_HUB_OFFLINE="1", SPLASH_DATA_DIR=str(dest/"data"))
    cmd = [str(args.python.absolute()), "-B", "-s", "-u", "-m", "server.server", str(args.model.resolve()),
           "--model", "local/qwen4", "--served-model-name", "qwen4", "--host", "127.0.0.1",
           "--port", str(args.port), "--binary", str(src/"build/splash"), "--max-concurrent-requests", "1",
           "--max-context", "131072", "--kv-format", "nvfp4", "--idle-release", "600", "--verify-rows", args.verify]
    if args.memory:
        cmd += ["--max-memory", args.memory]
    with (dest/"server.log").open("x") as log:
        proc = subprocess.Popen(cmd, cwd=src, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 300
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"startup failed, see {log.name}")
                try:
                    if read_status(url)["ready"]:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            with (dest/"requests.jsonl").open("x") as output:
                suite(url, output, args.mode, args.repeats, args.steady)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=60)


if __name__ == "__main__":
    main()

