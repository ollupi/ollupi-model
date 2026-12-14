#!/usr/bin/env python3
"""按 Ollupi 的请求形状压本地 OpenAI 兼容服务，定位失败点。

用法: python3 scripts/probe.py [base_url] [model]
默认 http://127.0.0.1:9931/v1 qwen4

依次跑：单轮流式、带 tools、多轮工具循环（提示词逐轮变长）、4 路并发。
每一步打印首个字节延迟、总耗时、是否收到 [DONE]，以及服务端的原始错误。
需要直接访问本地端口，必须在沙箱外运行。
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": f"tool_{i}",
            "description": f"a tool numbered {i}",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    for i in range(20)
]


def call(messages, tools=None, extra=None, timeout=240):
    """发一次流式请求，返回 (首字节秒数, 总秒数, 是否 [DONE], 文本, 工具调用数, 错误)。"""
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "messages": messages}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
        body["parallel_tool_calls"] = True
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    first = None
    done = False
    text = ""
    calls = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            while True:
                line = res.readline()
                if not line:
                    return first, time.time() - start, False, text, calls, "EOF before [DONE]"
                if not line.startswith(b"data: "):
                    continue
                if first is None:
                    first = time.time() - start
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    done = True
                    return first, time.time() - start, done, text, calls, None
                chunk = json.loads(payload)
                if "error" in chunk:
                    return first, time.time() - start, False, text, calls, f"stream error: {chunk['error']}"
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text += delta["content"]
                    calls += len(delta.get("tool_calls") or [])
    except urllib.error.HTTPError as err:
        return first, time.time() - start, False, text, calls, f"HTTP {err.code}: {err.read(300)!r}"
    except Exception as err:  # noqa: BLE001 - the point is to report whatever happened
        return first, time.time() - start, False, text, calls, f"{type(err).__name__}: {err}"


def report(label, out):
    first, total, done, text, calls, err = out
    state = err or ("ok" if done else "ended without [DONE]")
    print(f"{label}: first={first if first is None else round(first, 1)}s total={round(total, 1)}s "
          f"tool_deltas={calls} {state} text={text[:40]!r}")


def multiturn():
    pad = "Follow the rules strictly. " * 2500
    messages = [
        {"role": "system", "content": "You are a coding agent. " + pad},
        {"role": "user", "content": "List the files in the repo. Use tool_0."},
    ]
    for turn in range(4):
        size = sum(len(str(m)) for m in messages)
        print(f"-- turn {turn}: {len(messages)} messages, {size} chars")
        out = call(messages, TOOLS)
        report("   multiturn", out)
        if out[5]:
            break
        call_id = f"call_{turn}"
        messages.append({"role": "assistant", "content": out[3] or None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "tool_0", "arguments": '{"path":"."}'}}
        ]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": "a.go b.go c.go " * 2000})


def concurrent(n=4):
    results = []

    def one(i):
        out = call([{"role": "system", "content": "Be brief. " * 600},
                    {"role": "user", "content": f"say ok {i}"}], TOOLS)
        results.append((i, out))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, out in sorted(results):
        report(f"-- concurrent {i}", out)


if __name__ == "__main__":
    print(f"probing {BASE} model={MODEL}")
    report("plain", call([{"role": "user", "content": "say hi in 3 words"}]))
    report("tools", call([{"role": "user", "content": "what time is it? use tool_0"}], TOOLS))
    multiturn()
    concurrent()
