#!/bin/bash
set -eu
if lsof -nP -iTCP:9931 -sTCP:LISTEN >/dev/null; then
  echo "端口 9931 已被占用，请先停止占用该端口的服务。" >&2
  exit 1
fi
printf "实时速率监控（另开终端运行）  %q\n" "$(cd "$(dirname "$0")" && pwd)/splash-speed.py"
exec "$HOME/.local/bin/splash" serve --model local/qwen4 \
  --model-dir "$HOME/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --draft-model "$HOME/models/splash-dflash2" \
  --language-only --offline --served-model-name qwen4 --host 127.0.0.1 --port 9931 --kv-format nvfp4 \
  --max-concurrent-requests 1 --max-context "${1:-128K}"
