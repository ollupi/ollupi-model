#!/usr/bin/env python3
"""试探本地 OpenAI 兼容服务在哪些请求形状下返回 5xx。

用法: python3 scripts/shapes500.py [base_url] [model]
需要直接访问本地端口，必须在沙箱外运行。
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4"

TOOLS = [{"type": "function", "function": {"name": "tool_0", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
SMALL = [{"role": "user", "content": "say ok"}]
BIG = [{"role": "system", "content": "Follow the rules strictly. " * 12000}, {"role": "user", "content": "say ok"}]


def run(name, messages, extra=None, timeout=300):
    body = {"model": MODEL, "stream": True, "messages": messages}
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            for line in res:
                if line.startswith(b"data: ") and line[6:].strip() == b"[DONE]":
                    break
        print(f"{name}: ok ({time.time() - started:.1f}s)")
    except urllib.error.HTTPError as err:
        print(f"{name}: HTTP {err.code} {err.read(400)!r}")
    except Exception as err:  # noqa: BLE001 - report whatever the transport did
        print(f"{name}: {type(err).__name__}: {err}")


run("A max_tokens=8192 small", SMALL, {"max_tokens": 8192})
run("B max_tokens=0", SMALL, {"max_tokens": 0})
run("C max_tokens=1", SMALL, {"max_tokens": 1})
run("D tools + tool_choice none", SMALL, {"tools": TOOLS, "tool_choice": "none"})
run("E 60k prompt + max_tokens=8192", BIG, {"max_tokens": 8192}, timeout=600)
