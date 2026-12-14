#!/usr/bin/env python3
"""在上下文将满时触发一个长工具调用，看撞墙截断会不会让服务端 500。

用法: python3 scripts/toolwall.py [base_url] [model] [pad]
需要直接访问本地端口，必须在沙箱外运行。
"""

import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4"
PAD = int(sys.argv[3]) if len(sys.argv) > 3 else 12000

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run",
        "description": "run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}]

ASK = ("Use the run tool exactly once. Write one shell command that loops over all of these names and "
       "greps every file for its public declaration: ThreadStartParams ThreadPageParams UserInput ServerInfo "
       "WorkspaceListResult TurnSteerParams ThreadRenameParams ThreadArchiveParams ThreadDeleteParams "
       "TurnInterruptParams TurnSteerResult ThreadPageResult ThreadResult TurnRow UserInputResult. "
       "Do not explain, just write the command.")

body = {"model": MODEL, "stream": True, "tool_choice": "auto",
        "messages": [{"role": "system", "content": "Follow the rules strictly. " * PAD},
                     {"role": "user", "content": ASK}],
        "tools": TOOLS}
req = urllib.request.Request(
    BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
)
try:
    with urllib.request.urlopen(req, timeout=900) as res:
        finish, args, events = None, "", 0
        for line in res:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            events += 1
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                for part in (choice.get("delta") or {}).get("tool_calls") or []:
                    args += (part.get("function") or {}).get("arguments") or ""
            if chunk.get("usage"):
                print("usage", chunk["usage"])
        print(f"ok finish={finish} events={events} args_len={len(args)}")
except urllib.error.HTTPError as err:
    print(f"HTTP {err.code} {err.read(400)!r}")
except Exception as err:  # noqa: BLE001 - report whatever the transport did
    print(f"{type(err).__name__}: {err}")
