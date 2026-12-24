"""Supervise only our own processes. Never start or stop another ASR or LLM."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["AI_HOME"])
ADAPTERS = Path(__file__).resolve().parent
HOST = "127.0.0.1"
MODEL = "Qwen3-ASR-0.6B-6bit"
ASR = int(os.environ.get("ASR_PORT", "9933"))
CHAT = int(os.environ.get("PORT", "9931"))


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex((HOST, port)) == 0


def ready():
    conn = http.client.HTTPConnection(HOST, ASR, timeout=1)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read(65536))["data"][0]["id"] == MODEL
    except (OSError, http.client.HTTPException, ValueError, TypeError, IndexError, KeyError):
        return False
    finally:
        conn.close()


def running_omni():
    # If the standalone launcher is already running, leave it under its owner's control.
    pids = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-t", f"-iTCP:{ASR}", "-sTCP:LISTEN"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.split()
    if len(pids) != 1:
        return False
    files = subprocess.run(
        ["/usr/sbin/lsof", "-p", pids[0], "-a", "-d", "txt", "-Fn"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.splitlines()
    return "n" + str(ROOT / "runtime/omni/server/qwen3_asr_server") in files and ready()


def finish(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "low"
    if mode not in ("low", "text", "vision"):
        sys.exit("可用模式 low / text / vision / asr")
    if not (0 < ASR <= 65535 and 0 < CHAT <= 65535) or ASR == CHAT:
        sys.exit("端口设置无效或重复。")
    if listening(CHAT):
        sys.exit(f"端口 {CHAT} 已占用，未更改现有服务。")
    speech = llm = None
    try:
        if listening(ASR):
            if not running_omni():
                sys.exit(f"端口 {ASR} 被其他服务占用，未更改现有服务。")
            print("复用已启动的 SGLang-Omni，退出本窗口后语音服务仍会保留。")
        else:
            speech = subprocess.Popen(
                ["/bin/bash", ADAPTERS / "omni-asr.sh"], start_new_session=True
            )
            deadline = time.monotonic() + 90
            while not ready():
                if speech.poll() is not None or time.monotonic() > deadline:
                    sys.exit("SGLang-Omni 启动失败，未加载文字模型。")
                time.sleep(0.1)
            if speech.poll() is not None:
                sys.exit("语音进程已退出。")
        print(f"SGLang-Omni 已就绪  http://{HOST}:{ASR}/v1")
        print(f"启动 Qwen4  http://{HOST}:{CHAT}/v1    128K")
        llm = subprocess.Popen(
            ["/bin/bash", ADAPTERS / "qwen4.sh", mode, "128K"], start_new_session=True
        )
        print("按 Ctrl+C 停止本窗口启动的服务。")
        while llm.poll() is None and (speech is None or speech.poll() is None):
            time.sleep(0.5)
        sys.exit("子进程已退出，正在关闭本入口。")
    except KeyboardInterrupt:
        pass
    finally:
        finish(llm)
        finish(speech)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main()
