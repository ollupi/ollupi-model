"""Stop a recognized local service without signalling its process group."""

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from .services import check_port, loading_pid
from .settings import ADAPTERS, CACHE, CHAT, HOST, MAIN, OMNI, ROOT, SPEECH_NAME, SWIFT

HELP = """ai stop                 关闭 Qwen4 聊天服务
ai stop qwen4           同 ai stop，端口由 PORT 指定
ai stop asr             关闭独立的 Qwen3-ASR Omni 服务
ai stop swift           关闭独立的 Swift 语音服务
ai --dry-run stop       只检查目标，不发送信号"""


def process(pid):
    """Use start time as well as PID so a replacement won't match."""
    result = subprocess.run(
        ["/bin/ps", "-ww", "-p", pid, "-o", "uid=,lstart=,command="],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return None
    fields = result.stdout.strip().split(None, 6)
    if result.returncode or len(fields) != 7 or fields[0] != str(os.getuid()):
        raise ValueError(f"无法确认 PID {pid} 属于当前用户，未继续操作。")
    return fields[1:6], fields[6]


def matches_chat(pid, command):
    # A lock file can outlive a server. Check who actually holds it.
    if " -m server.server " in command:
        prefix, _, args = command.partition(" -m server.server ")
        runtime, sep, _ = prefix.partition("/python/bin/python3 ")
        return (
            bool(sep)
            and Path(runtime).parent == ROOT / "runtime"
            and Path(runtime).name.startswith("splash-")
            and f" --model local/qwen4 --binary {runtime}/engine/splash --port {CHAT} " in args
            and "--served-model-name=qwen4" in args.split()
            and loading_pid() == pid
        )
    binary = shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
    return any(
        command.startswith(f"{binary} -m {model} --alias qwen4 --lora-scaled ")
        and command.endswith(f" --host {HOST} --port {CHAT}")
        for model in (MAIN, CACHE["qwen4"].target(True))
    )


def matches_speech(pid, command, key):
    if key == "swift":
        # On macOS framework Python rewrites argv[0] to Python.app's executable.
        interpreter, separator, script = command.partition(" -Bu ")
        return bool(
            separator
            and script == str(ADAPTERS / "swift.py")
            and Path(interpreter).name.lower().startswith("python")
        )
    binary = ROOT / "runtime/omni/server/qwen3_asr_server"
    if not (
        f" --host {HOST} --port {OMNI} --model-path " in command
        and command.endswith(f" --model-name {SPEECH_NAME}")
    ):
        return False
    # The Omni adapter uses a relative executable. Verify its mapped path.
    paths = subprocess.run(
        ["/usr/sbin/lsof", "-a", "-p", pid, "-d", "txt", "-Fn"],
        capture_output=True,
        text=True,
        check=False,
    )
    if f"n{binary}" not in paths.stdout.splitlines():
        return False
    # Stopping a dual-owned Omni would also shut down its sibling LLM.
    parent = subprocess.check_output(["/bin/ps", "-p", pid, "-o", "ppid="], text=True).strip()
    if parent.isdecimal() and int(parent) > 1:
        info = process(parent)
        if info and f"{ADAPTERS / 'dual.py'} " in info[1]:
            raise ValueError("语音服务由 dual 管理。请用 ai stop 关闭这组服务。")
    return True


def stop(args, dry=False):
    if args in (["help"], ["--help"], ["-h"]):
        print(HELP)
        return
    if "--dry-run" in args:
        dry = True
        args = [arg for arg in args if arg != "--dry-run"]
    targets = {"qwen4": ("Qwen4", CHAT), "asr": ("Qwen3-ASR Omni", OMNI), "swift": ("Swift", SWIFT)}
    key = args[0] if args else "qwen4"
    if len(args) > 1 or key not in targets:
        raise ValueError(HELP)
    name, port = targets[key]
    pid = check_port(port)
    if not pid:
        if key == "qwen4" and loading_pid():
            raise ValueError(f"Splash 正在启动或退出，端口 {port} 尚未监听。请稍后再试。")
        print(f"{name} 未运行 · 端口 {port}")
        return
    if not pid.isdecimal() or int(pid) <= 1:
        raise ValueError(f"无法确定端口 {port} 的唯一进程，未发送信号。")
    info = process(pid)
    if info is None:
        print(f"{name} 的监听进程已退出。")
        return
    command = info[1]
    if key == "qwen4":
        matched = matches_chat(pid, command)
    else:
        matched = matches_speech(pid, command, key)
    if not matched:
        raise ValueError(f"端口 {port} 的 PID {pid} 未识别为 {name}，未发送信号。")
    label = f"{name} · 端口 {port} · PID {pid}"
    if dry:
        print(f"将停止  {label}  （预览，未发送信号）")
        return
    if check_port(port) != pid or process(pid) != info:
        raise ValueError("监听进程已变化，未发送信号。")
    print(f"正在停止  {label}", flush=True)
    try:
        os.kill(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 30
    while True:
        current = process(pid)
        if (
            current is None
            or current[0] != info[0]
            or (current != info and check_port(port) != pid)
        ):
            break
        if time.monotonic() >= deadline:
            raise ValueError(f"等待 {name} 退出超时，未强制结束。请用 ai status 查看。")
        time.sleep(0.25)
    print(f"已停止  {label}")
