"""Inspect local listeners without starting or stopping services."""

import http.client
import json
import re
import subprocess
from pathlib import Path

from . import cache as ssd
from .settings import (
    CACHE,
    CHAT,
    CHAT_NAME,
    DRAFT,
    HOST,
    LORA,
    LORA_SPLASH,
    OMNI,
    SWIFT,
    V6,
    V6_ENV,
    V6_NAME,
    V6_RUNTIME,
    VISION,
)


def check_port(port):
    if not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
        raise ValueError(f"端口无效  {port}")
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        check=False,
        text=True,
    )
    return ", ".join(result.stdout.split())


def running_performance(pid, port, ctx):
    # The alias local/qwen4 is shared by several models. Verify the listener's
    # resolved files even when idle release has closed the GGUF handles.
    if not pid.isdecimal():
        return False
    line = subprocess.run(
        ["/bin/ps", "-ww", "-p", pid, "-o", "command="], capture_output=True, check=False, text=True
    ).stdout.strip()
    _, marker, tail = line.partition(" -m server.server ")
    if not marker or not tail:
        return False
    bundle = Path(tail.partition(" --model ")[0])
    if bundle.parent != Path(V6_ENV["SPLASH_DATA_DIR"]) / "models/.resolved":
        return False
    flags = set(line.split())
    if f" --binary {V6_RUNTIME / 'engine/splash'} " not in line:
        return False
    required = {
        "--kv-format=nvfp4",
        "--idle-release=600.0",
        "--served-model-name=qwen4",
        "--max-concurrent-requests=1",
    }
    if not required <= flags or any(f.startswith(("--lora", "--max-memory")) for f in flags):
        return False
    conn = http.client.HTTPConnection(HOST, int(port), timeout=2)
    try:
        options = [V6]
        if ssd.location(CACHE["qwen4-v6"]):
            options.append(CACHE["qwen4-v6"].target(True))
        if not any(
            all((bundle / "target" / part.name).samefile(part) for part in ssd.shards(first))
            for first in options
        ):
            return False
        for path, source in [
            (bundle / "draft/model.safetensors", DRAFT / "model.safetensors"),
            (bundle / "vision/mmproj.gguf", VISION),
        ]:
            if not path.samefile(source):
                return False
        conn.request("GET", "/status")
        response = conn.getresponse()
        if response.status != 200:
            return False
        state = json.load(response)
        instance = state["instance"]
        if (
            instance["pid"] != int(pid)
            or instance["port"] != int(port)
            or instance["host"] != HOST
            or not state["ready"]
            or not state["vision"]
        ):
            return False
        current = state["maximum_context_tokens"]
        requested = int(ctx.rstrip("kKmM")) * {"K": 1024, "M": 1024**2}.get(ctx[-1].upper(), 1)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False
    finally:
        conn.close()
    if current != requested:
        raise ValueError(
            f"v6 已在运行，当前上下文为 {current} tokens。切换到 {ctx} 需要先停止服务。"
        )
    return True


def loading_pid():
    # A stopped Splash may leave a stale "ready" JSON file. Only trust an open lock.
    lock = Path.home() / f"Library/Application Support/Splash/runtime/serve-{CHAT}.lock"
    if lock.is_file():
        return subprocess.run(
            ["/usr/sbin/lsof", "-t", str(lock)], capture_output=True, check=False, text=True
        ).stdout.strip()
    return ""


def chat_weights(pid):
    # Inspect only the local listener and its engine. Idle services may unload.
    if not pid.isdecimal():
        return
    children = subprocess.run(
        ["/usr/bin/pgrep", "-P", pid], capture_output=True, check=False, text=True
    ).stdout.split()
    procs = ",".join([pid, *children])
    files = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-p", procs, "-Fn"], capture_output=True, check=False, text=True
    ).stdout.splitlines()
    paths = {Path(row[1:]) for row in files if row.startswith("n/")}
    for key, name in (("qwen4-v6", V6_NAME), ("qwen4", CHAT_NAME)):
        entry = CACHE[key]
        main, ple = entry.files
        target = next((p for p in (entry.folder / main, entry.source / main) if p in paths), None)
        if not target:
            continue
        print(f"聊天权重  {name}")
        print(f"          {target}")
        where = (
            "内置 SSD"
            if entry.folder / ple in paths
            else "外置 SSD"
            if entry.source / ple in paths
            else "未检测到"
        )
        print(
            f"实际读取  主分片 {'内置 SSD' if target.parent == entry.folder else '外置 SSD'} · PLE {where}"
        )
        for extra in (VISION, DRAFT / "model.safetensors", LORA, LORA_SPLASH):
            if extra in paths:
                print(f"          {extra}")
        break
    else:
        print("未检测到此端口打开 Qwen4 Q4 权重。")


def status(performance=True):
    p = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
    ).strip()
    print("内存压力", {"1": "正常", "2": "警告", "4": "严重"}.get(p, p), end="    ")
    for title, port in [("聊天", CHAT), ("Omni", OMNI), ("Swift", SWIFT)]:
        pid = check_port(port)
        state = f"PID {pid}" if pid else "空闲"
        if title == "聊天":
            listener = pid
            chat_pid = pid or loading_pid()
            if chat_pid and not pid:
                state = "启动中"
        print(f"{title} {port} {state}", end="   ")
    print()
    chat_weights(chat_pid)
    if performance:
        ssd.status(CACHE, verbose=False)
    if performance and listener:
        from .monitor import monitor

        monitor(HOST, CHAT, check_port)
        print("持续查看  ai status --watch")
