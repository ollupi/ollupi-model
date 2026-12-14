#!/usr/bin/env python3
"""只读监控本机 Splash 9931。默认每秒刷新，--once 只看累计值。"""
import json
import sys
import time
from urllib.request import build_opener, ProxyHandler

client = build_opener(ProxyHandler({}))
previous = None
try:
    while True:
        with client.open('http://127.0.0.1:9931/status', timeout=4) as response:
            state = json.load(response)
        now = time.monotonic()
        metrics = state['metrics']
        line = f"累计生成均速 {metrics['decode_tokens_per_second'] or 0:.1f} tok/s"
        active = state['active_requests']
        current = None
        if active:
            req = active[0]
            prefill = req['phase'] == 'prefill'
            label = '处理输入' if prefill else ('生成' if req['phase']=='decode' else req['phase'])
            count = req['prompt_processed' if prefill else 'generated_tokens']
            current = (req['id'], req['phase'], count, now)
            progress = f"{count:,}/{req['prompt_tokens']:,}" if prefill else f'{count:,}'
            line = f"#{req['id']} {label} {progress} tokens | {line}"
            if previous and previous[:2] == current[:2] and count >= previous[2]:
                rate = (count - previous[2]) / (now - previous[3])
                line = f'{label} {rate:.1f} tok/s | {line}'
        else:
            line = '空闲 | ' + line
        previous = current
        watch = sys.stdout.isatty() and '--once' not in sys.argv
        print(line, end='\033[K\r' if watch else '\n', flush=True)
        if '--once' in sys.argv:
            break
        time.sleep(1)
except KeyboardInterrupt:
    print()
except (OSError, KeyError, ValueError) as exc:
    sys.exit(f'无法读取 Splash 9931 状态，请检查服务是否运行。{exc}')
