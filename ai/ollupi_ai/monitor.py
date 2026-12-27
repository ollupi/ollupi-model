"""Read-only Splash throughput monitor for the local ai command."""

import http.client
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def sample(host, port):
    conn = http.client.HTTPConnection(host, int(port), timeout=2)
    try:
        conn.request("GET", "/status")
        res = conn.getresponse()
        if res.status != 200:
            return None
        data = json.loads(res.read(4 * 1024 * 1024))
        instance = data["instance"]
        if (
            instance["port"] != int(port)
            or not isinstance(instance["pid"], int)
            or not isinstance(data.get("active_requests"), list)
            or not all(isinstance(r, dict) for r in data["active_requests"])
            or not isinstance(data["metrics"], dict)
            or not isinstance(data["metrics"].get("decode_output_tokens"), int)
        ):
            return None
        return (
            time.monotonic(),
            (instance["pid"], instance.get("id", instance.get("started_at"))),
            data,
        )
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        conn.close()


def rate(previous, current):
    # Use elapsed wall time, including stalls. Decode wall time alone hides them.
    if not previous or not current or previous[1] != current[1]:
        return None
    elapsed = current[0] - previous[0]
    delta = (
        current[2]["metrics"]["decode_output_tokens"]
        - previous[2]["metrics"]["decode_output_tokens"]
    )
    if elapsed <= 0 or delta < 0:
        return None
    return delta / elapsed


def console_log(pid):
    # Never open a terminal or a pipe. A foreground launcher may have no log.
    result = subprocess.run(
        ["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "1", "-Fn"],
        text=True,
        capture_output=True,
        check=False,
    )
    for line in result.stdout.splitlines():
        if line.startswith("n/") and line.endswith(".log"):
            path = Path(line[1:])
            if path.is_file():
                return path
    return None


def recent(path):
    if not path:
        return []
    try:
        with path.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 65536))
            lines = f.read(65536).decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    rows = []
    for line in reversed(lines):
        match = re.search(
            r"Done · request (\d+) · input ([\d,]+) · cached ([\d,]+).*? · output ([\d,]+)", line
        )
        if not match:
            continue
        req, prompt, cached, output = match.groups()
        ttft = re.search(r"TTFT ([\d.]+s)", line)
        speed = re.search(r"([\d.]+) tok/s", line)
        cycle = re.search(r"([\d.]+) tok/cycle", line)
        row = (
            f"  #{req}  输入 {prompt}  缓存 {cached}  输出 {output}"
            f"  TTFT {ttft[1] if ttft else '—'}"
        )
        if speed:
            row += f"  {speed[1]} tok/s"
        if cycle:
            row += f"  {cycle[1]} tok/cycle"
        rows.append(row)
        if len(rows) == 3:
            break
    return rows


def render(current, previous, log):
    if not current:
        return "暂时无法读取 Splash 性能数据"
    _, _, data = current
    m = data["metrics"]
    active = data.get("active_requests") or []
    running = [r for r in active if r.get("phase") in ("prefill", "decode")]
    waiting = len(active) - len(running)
    speed = rate(previous, current)
    if not data.get("ready", True):
        live = "服务未就绪"
    elif speed is not None:
        live = f"{speed:.1f} tok/s  （近 {current[0] - previous[0]:.1f} 秒）"
    elif not active:
        live = "空闲"
    elif not any(r["phase"] == "decode" for r in running):
        live = "尚未开始生成"
    else:
        live = "采样中…"
    state = "空闲" if not active else f"执行 {len(running)}  等待 {waiting}"
    lines = [f"实时生成  {live}    {state}" if live != state else f"实时生成  {live}"]
    budget = (data.get("memory_plan") or {}).get("budget") or {}
    ceiling = budget.get("hard_budget_bytes")
    allocated = (data.get("memory_actual") or {}).get("allocated_bytes")
    if isinstance(ceiling, int) and isinstance(allocated, int):
        lines.append(f"Metal 已分配 {allocated / 2**30:.2f} GiB · 上限 {ceiling / 2**30:g} GiB")
    disk = data.get("disk") or {}
    kv = disk.get("kv_bytes")
    restored = (data.get("cache") or {}).get("kv_disk_hit_tokens")
    if isinstance(kv, int) and isinstance(restored, int) and disk.get("limit_bytes"):
        kind = "持久" if disk.get("persistent") else "临时"
        lines.append(
            f"SSD {kind}缓存  KV {kv / 2**20:.2f} MiB · 本次运行从盘恢复 {restored:,} tokens"
        )
    for req in running[:4]:
        phase = "生成" if req["phase"] == "decode" else "预填充"
        lines.append(
            f"  #{req['id']}  {phase}  输入 {req['prompt_processed']:,}/{req['prompt_tokens']:,}"
            f"  已生成 {req['generated_tokens']:,} tokens"
        )

    def avg(key, counter):
        value = m.get(key)
        return f"{value:.1f} tok/s" if m.get(counter) and value is not None else "—"

    lines.append(
        f"累计均速  生成 {avg('decode_tokens_per_second', 'decode_output_tokens')}"
        f"    预填充 {avg('prefill_tokens_per_second', 'prefill_input_tokens')}"
    )
    ttft = m.get("ttft_ms") or {}
    if ttft.get("samples") and all(ttft.get(key) is not None for key in ("p50", "p95")):
        lines.append(
            f"首 Token  P50 {ttft['p50'] / 1000:.2f}s    P95 {ttft['p95'] / 1000:.2f}s"
            f"    共 {ttft['samples']} 次"
        )
    if (
        m.get("drafted_tokens")
        and m.get("draft_acceptance_rate") is not None
        and "accepted_draft_tokens" in m
    ):
        lines.append(
            f"草稿接受率  {m['draft_acceptance_rate']:.1%}"
            f"  （{m['accepted_draft_tokens']:,}/{m['drafted_tokens']:,}）"
        )
    rows = recent(log)
    if rows:
        lines.extend(["最近完成的请求（最新在前）", *rows])
    return "\n".join(lines)


def monitor(host, port, check_port, watch=False):
    previous = log = None
    tty = watch and sys.stdout.isatty() and os.getenv("TERM") != "dumb"
    try:
        if tty:
            print("\033[?1049h", end="", flush=True)
        while True:
            start = time.monotonic()
            current = sample(host, port)
            if (
                not watch
                and current
                and any(r.get("phase") == "decode" for r in current[2].get("active_requests", []))
            ):
                previous = current
                time.sleep(1)
                current = sample(host, port)
            if current and (not previous or previous[1] != current[1] or not watch):
                pid = current[1][0]
                log = console_log(pid) if check_port(port) == str(pid) else None
            header = ""
            if watch:
                pid = f"PID {current[1][0]}" if current else "等待服务"
                header = f"Splash  {host}:{port}  {pid}    {time.strftime('%H:%M:%S')}    Ctrl+C 退出监控\n"
            try:
                body = render(current, previous, log)
            except (KeyError, TypeError, ValueError, AttributeError):
                body = "Splash 性能数据格式不兼容"
                current = None
            if tty:
                print(
                    "\033[H" + (header + body).replace("\n", "\033[K\n") + "\033[J",
                    end="",
                    flush=True,
                )
            else:
                print(header + body, flush=True)
            if not watch:
                return
            previous = current
            time.sleep(max(0.1, 1 - (time.monotonic() - start)))
    finally:
        if tty:
            print("\033[?1049l", end="", flush=True)
