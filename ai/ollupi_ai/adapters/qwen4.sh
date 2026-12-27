#!/bin/bash
set -euo pipefail
umask 077
cd "$AI_HOME"
mode=$1
vision=(--language-only)
case "$mode" in
  vision) budget=18G; ctx=128K; vision=(--mmproj "$AI_HOME/models/qwen4/mmproj-BF16.gguf") ;;
  text) budget=16G; ctx=128K ;;
  low) budget=14G; ctx=64K ;;
  *) echo "未知 Qwen4 模式" >&2; exit 2 ;;
esac
ctx=${2:-$ctx}
port=${PORT:-9931}
if (( $# > 2 )) || ! [[ $ctx =~ ^[1-9][0-9]*[KkMm]?$ && $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo "端口或上下文长度无效" >&2
  exit 2
fi
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
  echo "端口 $port 已占用，未改动正在运行的服务。" >&2
  exit 1
fi
if [[ -n "${SPLASH_BIN:-}" ]]; then
  engine=("$SPLASH_BIN")
else
  runtime="$AI_HOME/runtime/splash-1.9.0-arm64-macos26"
  engine=("$runtime/python/bin/python3" -s -u "$runtime/install/launcher.py")
  export PYTHONDONTWRITEBYTECODE=1
fi
model="$AI_HOME/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
model=${AI_CHAT_GGUF:-$model}
draft="$AI_HOME/models/splash-dflash2"
[[ -x "${engine[0]}" ]] || { echo "找不到 Splash 入口 ${engine[0]}" >&2; exit 1; }
for file in "$model" "${model/00001-of/00002-of}" "$draft/model.safetensors" "${vision[1]:-$model}"; do
  [[ -r "$file" ]] || { echo "无法读取 $file" >&2; exit 1; }
done
cache="$HOME/.local/share/ollupi-ai/cache/splash/qwen4-$port"
mkdir -p "$cache"
echo "Splash $mode · Metal $budget · $ctx · 端口 $port"
echo "会话缓存跨重启保留在 ${cache}。服务运行时请保持外置盘连接。"
exec "${engine[@]}" serve --model local/qwen4 --model-dir "$model" \
  --draft-model "$draft" "${vision[@]}" --offline \
  --served-model-name qwen4 --host 127.0.0.1 --port "$port" \
  --max-concurrent-requests 1 --max-context "$ctx" --max-memory "$budget" \
  --kv-format nvfp4 --ple-file-cache off --idle-release "${IDLE_RELEASE:-2m}" \
  --persistent-cache --cache-dir "$cache" --max-cache-disk 32G --max-cache-disk-writes 64G
