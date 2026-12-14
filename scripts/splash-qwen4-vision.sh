#!/bin/bash
set -eu
usage() {
  echo "用法  $0 [performance|balanced|eco] [上下文长度]"
  echo "performance 性能 自动预算 128K 识图 10分钟"
  echo "balanced 均衡 18G 128K 识图 2分钟（默认）"
  echo "eco 省内存 16G 64K 纯文本 1分钟"
}
mode=balanced
ctx=128K
idle=2m
memory=(--max-memory 18G --idle-release 2m)
case ${1:-} in
  -h|--help) usage; exit 0 ;;
  performance) mode=performance; idle=10m; memory=(--idle-release 10m); shift ;;
  balanced) shift ;;
  eco) mode=eco; ctx=64K; idle=1m; memory=(--max-memory 16G --idle-release 1m); shift ;;
esac
ctx=${1:-$ctx}
if (( $# > 1 )) || ! [[ $ctx =~ ^[1-9][0-9]*[KkMm]?$ ]]; then
  usage >&2
  exit 2
fi
if lsof -nP -iTCP:9931 -sTCP:LISTEN >/dev/null; then
  echo "端口 9931 已被占用，请先停止占用该端口的服务。" >&2
  exit 1
fi
projector="$HOME/models/qwen4/mmproj-BF16.gguf"
vision=(--mmproj "$projector")
if [[ $mode == eco ]]; then
  vision=(--language-only)
elif [[ ! -r "$projector" ]]; then
  echo "无法读取视觉权重 $projector" >&2
  exit 1
fi
printf "实时速率监控（另开终端运行）  %q\n" "$(cd "$(dirname "$0")" && pwd)/splash-speed.py"
echo "Splash $mode · $ctx · 空闲释放 $idle"
exec "$HOME/.local/bin/splash" serve --model local/qwen4 \
  --model-dir "$HOME/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --draft-model "$HOME/models/splash-dflash2" \
  "${vision[@]}" --offline --served-model-name qwen4 --host 127.0.0.1 --port 9931 --kv-format nvfp4 \
  "${memory[@]}" --max-concurrent-requests 1 --max-context "$ctx"
