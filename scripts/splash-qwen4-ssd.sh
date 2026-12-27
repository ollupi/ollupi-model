#!/bin/bash
# 复现双分片 UD-Q4_K_XL 实验。日常使用见 ai/README.md。
set -euo pipefail
umask 077
usage() {
  echo "用法  SSD_VOLUME=/Volumes/外置盘 $0 [vision|text|low] [上下文长度]"
  echo "vision   18 GiB Metal 预算，128K，支持图片（默认）"
  echo "text     16 GiB Metal 预算，128K，纯文本"
  echo "low      14 GiB Metal 预算，64K，纯文本"
  echo "SSD_VOLUME 指定可写挂载点。可用 PORT、SPLASH_BIN、IDLE_RELEASE 覆盖默认值。"
}
mode=${1:-vision}
vision=(--language-only)
case "$mode" in
  vision) budget=18G; ctx=128K; vision=(--mmproj "$HOME/models/qwen4/mmproj-BF16.gguf") ;;
  text) budget=16G; ctx=128K ;;
  low) budget=14G; ctx=64K ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
ctx=${2:-$ctx}
port=${PORT:-9931}
if (( $# > 2 )) || ! [[ $ctx =~ ^[1-9][0-9]*[KkMm]?$ && $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  usage >&2
  exit 2
fi
volume=${SSD_VOLUME:-}
if [[ -z "$volume" ]]; then
  usage >&2
  exit 2
fi
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
  echo "端口 $port 已占用，未改动正在运行的服务。" >&2
  exit 1
fi
if [[ ! -d "$volume" || ! -w "$volume" || "$(stat -f %d "$volume")" == "$(stat -f %d "$volume/..")" ]]; then
  echo "找不到可写挂载点 ${volume}，未回退到系统盘。" >&2
  exit 1
fi
splash=${SPLASH_BIN:-"$volume/AI-Models/bin/splash-1.9"}
model="$HOME/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
draft="$HOME/models/splash-dflash2"
[[ -x "$splash" ]] || { echo "找不到 Splash 入口 $splash" >&2; exit 1; }
for file in "$model" "${model/00001-of/00002-of}" "$draft/model.safetensors" "${vision[1]:-$model}"; do
  [[ -r "$file" ]] || { echo "无法读取 $file" >&2; exit 1; }
done
cache="$volume/AI-Models/cache/splash/qwen4-$port"
mkdir -p "$cache"
echo "Splash $mode · Metal $budget · $ctx · 端口 $port"
echo "会话缓存跨重启保留在 ${cache}。服务运行时请保持外置盘连接。"
exec "$splash" serve --model local/qwen4 --model-dir "$model" \
  --draft-model "$draft" "${vision[@]}" --offline \
  --served-model-name qwen4 --host 127.0.0.1 --port "$port" \
  --max-concurrent-requests 1 --max-context "$ctx" --max-memory "$budget" \
  --kv-format nvfp4 --ple-file-cache off --idle-release "${IDLE_RELEASE:-2m}" \
  --persistent-cache --cache-dir "$cache" --max-cache-disk 32G --max-cache-disk-writes 64G
