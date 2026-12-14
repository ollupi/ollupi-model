#!/usr/bin/env python3
"""扫描 max_tokens，找到截断落在工具调用参数 JSON 中间时的服务端反应。

用法: python3 scripts/toolcut.py [base_url] [model]
需要直接访问本地端口，必须在沙箱外运行。
"""

import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run",
        "description": "run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}]

ASK = ("Use the run tool exactly once. Write ONE shell command of at least 3000 characters that loops over "
       "200 different names and greps every Swift file for each one, with a long awk regex per name. "
       "Do not explain, just write the command.")

NAMES = " ".join(f"Type{i}Params" for i in range(60))
ASK = ASK + " The names include: " + NAMES


def run(max_tokens):
    body = {"model": MODEL, "stream": True, "tool_choice": "auto", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": ASK}], "tools": TOOLS}
    req = urllib.request.Request(
        BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as res:
            finish, args = None, ""
            for line in res:
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    break
                chunk = json.loads(payload)
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    for part in (choice.get("delta") or {}).get("tool_calls") or []:
                        args += (part.get("function") or {}).get("arguments") or ""
            print(f"max_tokens={max_tokens}: ok finish={finish} args_len={len(args)}")
    except urllib.error.HTTPError as err:
        print(f"max_tokens={max_tokens}: HTTP {err.code} {err.read(300)!r}")
    except Exception as err:  # noqa: BLE001 - report whatever the transport did
        print(f"max_tokens={max_tokens}: {type(err).__name__}: {err}")


for budget in (120, 200, 300, 500, 800, 4000):
    run(budget)
