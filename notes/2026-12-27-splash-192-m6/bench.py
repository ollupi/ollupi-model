"""Compare local releases on the same offline model files, sequentially."""

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import URLError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from splash_pr_ab import ask, read_status, user

HOME = Path.home()
BASE = HOME / ".local/share/ollupi-ai"
MODEL = BASE / "models/qwen4-v6"
URL = "http://127.0.0.1:19938"
LIVE = "http://127.0.0.1:9931"
SEQ = " ".join(map(str, range(1, 160)))
DATA = "".join(
    f"Batch {i} zone {'ABCD'[i % 4]} units {(i * 29) % 7919} status {('open', 'paid', 'late')[i % 3]}.\n"
    for i in range(250)
)
CASES = [
    (
        "zh-1",
        "请用日常例子给刚入门的程序员讲清楚进程、线程、协程有什么区别，解释各自在什么情况下能减少等待。写五段，至少600字。",
    ),
    (
        "code-1",
        "Write a Python function to merge overlapping intervals. Include unit tests. Return only Python code.",
    ),
    (
        "json-1",
        "Generate a JSON array of 15 example books, each with integer id, title, author, year, topics (a list of 3 strings), and a short synopsis. Return JSON only.",
    ),
    (
        "tech-1",
        "我们在 Mac mini 上跑一个 35B 的 MoE 模型，统一内存只有 32GB。为什么降低权重量化位宽有时反而使推理变慢？请分五点详细分析，提出可复现实验。",
    ),
    (
        "code-2",
        "Implement a TypeScript async function mapLimit with bounded concurrency, ordered output and error propagation. Include example tests covering edge cases. Output code only.",
    ),
    (
        "zh-2",
        "写一篇至少800字的中文短篇小说。清晨一名修表师发现整条街上的钟都慢了七分钟。直接开始故事，给出具体的场景和对话。",
    ),
    (
        "tech-2",
        "设计一个本地笔记应用的离线同步方案，允许两台设备同时编辑同一篇文章。详细讨论数据结构、冲突合并和异常恢复，给出伪代码。",
    ),
    (
        "json-2",
        "为一家自行车维修店生成12个工单，输出 JSON 数组，每项包含 id、故障描述、检测步骤数组、维修建议和费用。各项内容不同，禁止 Markdown。",
    ),
    ("copy-1", "Copy this sequence exactly, with spaces and no introduction.\n" + SEQ),
    (
        "long-1",
        DATA
        + "Write a detailed audit plan for this table. Explain each column, the patterns in the data and how to flag inconsistencies. Quote examples. Write at least 450 words.",
    ),
]
WARM = [
    (
        "warm-1",
        "Write a Python function that filters duplicate strings in a list preserving order and include a test.",
    ),
    ("warm-2", "请用中文分五点介绍如何优化本地大模型推理性能，每一点举例说明。"),
]


def daily():
    s = read_status(LIVE)
    if s["active_requests"] or not s["weights"]["released"] or s["weights"]["restoring"]:
        raise RuntimeError("Daily service has started loading, abort benchmark")
    return s["instance"]["id"], s["requests"]["submitted"]


def run(n):
    initial = daily()
    version = ("1.9.1", "1.9.2", "1.9.2", "1.9.1")[n - 1]
    rt = BASE / f"runtime/splash-{version}-arm64-macos26"
    release = json.loads((rt / "release.json").read_text())
    assert release["version"] == version and release["clean"]
    files = list(MODEL.glob("*.gguf"))
    assert len(files) == 2
    expected = {f"target/{f.name}": f for f in files}
    expected.update(
        {
            "draft/config.json": MODEL / "splash-dflash2/config.json",
            "draft/model.safetensors": MODEL / "splash-dflash2/model.safetensors",
            "vision/mmproj.gguf": MODEL / "qwen4/mmproj-BF16.gguf",
        }
    )
    models = BASE / f"cache/splash-{version}-atomic-v6/models/.resolved"
    bundle = next(
        p
        for p in models.iterdir()
        if all((p / k).resolve() == v.resolve() and v.is_file() for k, v in expected.items())
    )
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 19938))
    tag = f"{n}-{version}"
    file = HERE / f"{tag}.jsonl"
    if file.exists():
        raise FileExistsError(file)
    with tempfile.TemporaryDirectory(prefix="m6-bench-") as tmp, (HERE / f"{tag}.log").open("w") as log:
        env = {
            "HOME": str(HOME),
            "PATH": os.environ["PATH"],
            "TMPDIR": tmp,
            "PYTHONPATH": str(rt),
            "HF_HUB_OFFLINE": "1",
            "SPLASH_DATA_DIR": tmp,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        cmd = [
            str(rt / "python/bin/python3"),
            "-B",
            "-s",
            "-u",
            "-P",
            "-m",
            "server.server",
            str(bundle),
            "--model",
            "local/qwen4",
            "--served-model-name",
            "qwen4",
            "--host",
            "127.0.0.1",
            "--port",
            "19938",
            "--binary",
            str(rt / "engine/splash"),
            "--max-concurrent-requests",
            "1",
            "--max-context",
            "131072",
            "--kv-format",
            "nvfp4",
            "--idle-release",
            "120",
            "--verify-rows",
            "auto",
            "--max-memory",
            str(18 << 30),
            "--max-cache-disk",
            str(8 << 30),
            "--persistent-cache",
            "--cache-dir",
            tmp + "/kv",
        ]
        print("START", tag, time.strftime("%T"), flush=True)
        proc = subprocess.Popen(cmd, cwd=rt, env=env, stdout=log, stderr=log, start_new_session=True)
        stop = threading.Event()

        def watch():
            while not stop.wait(0.75):
                try:
                    if daily() == initial:
                        continue
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    print("Stopping benchmark, daily status changed:", exc, file=sys.stderr)
                if proc.poll() is None:
                    proc.terminate()
                return

        guard = threading.Thread(target=watch, daemon=True)
        guard.start()
        try:
            deadline = time.monotonic() + 180
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"startup failed, see {log.name}")
                try:
                    s = read_status(URL)
                    if s["ready"]:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            assert (
                s["instance"]["pid"] == proc.pid
                and s["verify_rows"] == "auto"
                and s["maximum_context_tokens"] == 131072
                and s["vision"]
                and s["identity"]["kv"]["format"] == "nvfp4"
            )
            schedule = CASES if n <= 2 else list(reversed(CASES[:8])) + CASES[8:]
            with file.open("x") as out:
                for label, prompt in WARM + schedule:
                    assert daily() == initial
                    before = read_status(URL)["scheduler"]["decode_batches"]
                    _, row = ask(URL, [user(prompt)], 96 if label.startswith("warm") else 192, label)
                    row["decode_batches"] = read_status(URL)["scheduler"]["decode_batches"] - before
                    row.update(run=n, version=version, commit=release["commit"])
                    m = row["metrics"]
                    spec = m["speculation"]
                    print(
                        tag,
                        label,
                        row["completion"],
                        round(m["request_latency"]["stream_tokens_per_second"], 1),
                        spec["cycles"],
                        row["text_sha256"][:7],
                        row["pressure"],
                        row["thermal"],
                        flush=True,
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
            assert daily() == initial
        finally:
            stop.set()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=30)
            guard.join()


if __name__ == "__main__":
    if not sys.argv[1:] or any(n not in ("1", "2", "3", "4") for n in sys.argv[1:]):
        raise SystemExit("Usage: python3 bench.py 1 2 3 4")
    with (MODEL / ".lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for n in map(int, sys.argv[1:]):
            run(n)
            time.sleep(2)
