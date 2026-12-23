"""用同一批合成询价测量公共目录在请求前后两种位置的影响。"""

import argparse
import json
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.parse import urlsplit


def inquiry(batch, index, rows, layout):
    # 从表中间逆序查询，热身和正式查询互不重复。
    sku = (rows // 2 - index) % rows
    prices = [100 + (i * 137 + 29) % 900 for i in range(rows)]
    catalog = "供应商报价表（单位元）\n" + "".join(
        f"型号 S{i:04d} | 单价 {price} | 起订 {50 + i % 40} 件\n"
        for i, price in enumerate(prices)
    )
    query = f"询价型号 S{sku:04d}\n"
    header = f"批次 {batch}\n"
    instruction = "只返回询价型号对应的单价数字，不要单位或解释。"
    if layout == "system_catalog":
        # 只使用本脚本生成的可信静态表。不要把用户或外部供应商输入提升到 system。
        messages = [dict(role="system", content=header + catalog),
                    dict(role="user", content=query + instruction)]
    else:
        parts = catalog + query if layout == "catalog_first" else query + catalog
        messages = [dict(role="user", content=header + parts + instruction)]
    return messages, str(prices[sku])


def read_stream(lines, start):
    first = None
    answer = []
    usage = {}
    finish = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(str(event["error"])[:200])
        usage = event.get("usage") or usage
        for choice in event.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            content = (choice.get("delta") or {}).get("content")
            if content:
                if first is None:
                    first = time.perf_counter() - start
                answer.append(content)
    else:
        raise ValueError("EOF before [DONE]")
    if first is None:
        raise ValueError("no visible content")
    details = usage.get("prompt_tokens_details") or {}
    return dict(answer="".join(answer).strip(), finish=finish,
                first_text_ms=round(first * 1000, 2),
                prompt_tokens=usage.get("prompt_tokens"),
                cached_tokens=details.get("cached_tokens"),
                completion_tokens=usage.get("completion_tokens"))


def measure(args, batch, layout, index):
    messages, expected = inquiry(batch, index, args.rows, layout)
    body = dict(model=args.model, messages=messages,
                stream=True, stream_options=dict(include_usage=True),
                temperature=0, max_tokens=32)
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    if args.template_reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": args.template_reasoning_effort}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    row = dict(index=index, expected=expected, correct=False)
    # 本机可能设置了系统代理，回环请求应直接到模型服务。
    local = urlsplit(args.base_url).hostname in ("localhost", "127.0.0.1", "::1")
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
              if local else urllib.request.build_opener())
    start = time.perf_counter()
    try:
        with opener.open(request, timeout=120) as response:
            row.update(read_stream(response, start))
        row["correct"] = row["answer"] == expected and row["finish"] == "stop"
    except urllib.error.HTTPError as exc:
        row["error"] = f"HTTP {exc.code} {exc.read(200).decode(errors='replace')}"
    except (OSError, HTTPException, ValueError) as exc:
        row["error"] = str(exc)
    row["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return row


def summarize(blocks):
    samples = [row for block in blocks for row in block["samples"]]
    correct = [row for row in samples if row["correct"]]
    elapsed = sum(block["seconds"] for block in blocks)
    result = dict(requests=len(samples), correct=len(correct),
                  errors=sum("error" in row for row in samples),
                  correct_per_second=round(len(correct) / elapsed, 3))
    for key in ("first_text_ms", "total_ms", "prompt_tokens", "cached_tokens"):
        values = [row[key] for row in correct]
        result["median_" + key] = (statistics.median(values)
                                   if values and None not in values else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9931/v1")
    parser.add_argument("--model", default="qwen4")
    effort = parser.add_mutually_exclusive_group()
    effort.add_argument("--reasoning-effort", help="请求顶层参数，Splash 用 none")
    effort.add_argument("--template-reasoning-effort", help="模板参数，Qwen4 关闭思考用 off")
    parser.add_argument("--system-catalog", action="store_true",
                        help="单独测试将内置合成报价表放在 system 消息中")
    parser.add_argument("--rows", type=int, default=96, help="公共报价表行数，默认 96")
    parser.add_argument("--requests", type=int, default=5, help="每组正式请求数")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    if not (1 <= args.concurrency <= args.requests < args.rows <= 900 and args.rounds > 0):
        parser.error("需要 1 <= concurrency <= requests < rows <= 900，rounds >= 1")

    run = secrets.token_hex(4)
    report = dict(started=datetime.now(timezone.utc).isoformat(), run=run,
                  config=vars(args), blocks=[], summary={})
    layouts = ("system_catalog",) if args.system_catalog else ("query_first", "catalog_first")
    with ThreadPoolExecutor(args.concurrency) as pool:
        for r in range(args.rounds):
            batch = f"{run}-{r}"
            for layout in (layouts if r % 2 == 0 else layouts[::-1]):
                warmup = measure(args, batch, layout, 0)
                if "error" in warmup:
                    sys.exit(f"{layout} 热身失败，{warmup['error']}")
                start = time.perf_counter()
                futures = [pool.submit(measure, args, batch, layout, i)
                           for i in range(1, args.requests + 1)]
                samples = [f.result() for f in futures]
                block = dict(batch=batch, layout=layout, warmup=warmup, samples=samples,
                             seconds=time.perf_counter() - start)
                report["blocks"].append(block)
                print(batch, layout, summarize([block]), file=sys.stderr, flush=True)
    for layout in layouts:
        report["summary"][layout] = summarize(
            [block for block in report["blocks"] if block["layout"] == layout])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(s["correct"] != s["requests"] for s in report["summary"].values()))


if __name__ == "__main__":
    sys.exit(main())
