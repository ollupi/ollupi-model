#!/usr/bin/env python3
"""在上下文将满（约 63k tokens）时发一次流式请求，看服务端如何收尾。

用法: python3 scripts/edge.py [base_url] [model] [pad_words]
需要直接访问本地端口，必须在沙箱外运行。
"""

import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4"
PAD = sys.argv[3] if len(sys.argv) > 3 else "9000"
USER = sys.argv[4] if len(sys.argv) > 4 else "Count from 1 to 100, then stop."

pad = "Follow the rules strictly. " * int(PAD)
messages = [
    {"role": "system", "content": pad},
    {"role": "user", "content": USER},
]
body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "messages": messages}
req = urllib.request.Request(
    BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
)

start = time.time()
first = None
chunks = 0
finish = None
end = None
try:
    with urllib.request.urlopen(req, timeout=900) as res:
        for line in res:
            if not line.startswith(b"data: "):
                continue
            if first is None:
                first = time.time() - start
            payload = line[6:].strip()
            if payload == b"[DONE]":
                end = "DONE"
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                end = "STREAM ERROR " + json.dumps(chunk["error"])[:200]
                break
            chunks += len(chunk.get("choices") or [])
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
            if chunk.get("usage"):
                print("usage", chunk["usage"])
except Exception as err:  # noqa: BLE001 - report whatever the transport did
    end = f"{type(err).__name__}: {err}"
print(f"first={first if first is None else round(first, 1)}s total={round(time.time() - start, 1)}s "
      f"chunks={chunks} finish={finish} end={end}")
