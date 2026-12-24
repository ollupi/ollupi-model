import errno
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

home = Path(os.environ["AI_HOME"])
models = Path(os.environ.get("AI_H3_DIR", home / "models/mmh3"))
for _, name, size, _ in json.loads((home / "runtime/h3/manifest.json").read_text()):
    f = models / name
    if not f.is_file() or f.stat().st_size != size:
        sys.exit("模型尚未完整下载  " + name)
guard = open(home / "tmp/h3/generate.lock", "a")  # noqa: SIM115 - held until process exit
try:
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("已有 FastH3 任务，请等待结束。")


def number(key, default):
    x = int(os.getenv(key, str(default)))
    if x < 1 and key != "SEED":
        sys.exit(key + " 需要正整数")
    return str(x)


w, h, frames, seed = (
    number("WIDTH", 768),
    number("HEIGHT", 448),
    number("FRAMES", 56),
    number("SEED", 61824),
)
if int(w) % 32 or int(h) % 32:
    sys.exit("宽高需要为 32 的整数倍。")
prompt = sys.argv[1].strip() if len(sys.argv) > 1 else ""
if not prompt:
    prompt = (home / "runtime/h3/lighthouse.txt").read_text().strip()
out = (
    home
    / "outputs"
    / ("fasth3-" + time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()) + ".mp4")
)
args = [
    str(home / "bin/mmh3"),
    "generate",
    "--models",
    str(models),
    "--out",
    str(out),
    "--prompt",
    prompt,
    "--seed",
    seed,
    "--width",
    w,
    "--height",
    h,
    "--frames",
    frames,
    "--steps",
    "4",
    "--vram-budget",
    os.getenv("H3_BUDGET", "18"),
    "--patch",
    "minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors",
]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def busy_on(port):
    try:
        with opener.open(f"http://127.0.0.1:{port}/status", timeout=2) as r:
            s = json.load(r)
        return bool(
            s.get("active_requests")
            or s.get("admission", {}).get("waiting")
            or s.get("weights", {}).get("restoring")
            or not s.get("weights", {}).get("released", False)
        )
    except urllib.error.URLError as e:
        return getattr(e.reason, "errno", None) != errno.ECONNREFUSED
    except (OSError, ValueError):
        return True


def busy():
    ports = {9931}
    for line in subprocess.check_output(
        ["/bin/ps", "-Aww", "-o", "command="], text=True, errors="replace"
    ).splitlines():
        if " -m server.server " in line and "/engine/splash" in line:
            match = re.search(r"--port[= ]([0-9]+)", line)
            if match:
                ports.add(int(match[1]))
    return any(busy_on(p) for p in ports)


if busy():
    print("等候本机 Splash 释放权重，按 Ctrl+C 取消。", flush=True)
    while busy():
        time.sleep(6)
print("FastH3 4 步", w, h, frames, "seed", seed, "输出文件", out, flush=True)
start = time.monotonic()
if os.getenv("H3_STATS") == "1":
    args = ["/usr/bin/time", "-l"] + args
proc = subprocess.Popen(args, start_new_session=True)


def stop():
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


try:
    while proc.poll() is None:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            if busy() and proc.poll() is None:
                stop()
                print("聊天模型重新加载，已终止本次视频生成以避免内存不足。", flush=True)
                sys.exit(75)
finally:
    if proc.poll() is None:
        stop()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
if proc.returncode != 0:
    sys.exit(proc.returncode)
if not out.exists() or out.stat().st_size == 0:
    sys.exit("输出为空。")
print("已保存", out, "耗时 %.2f 秒" % (time.monotonic() - start))
