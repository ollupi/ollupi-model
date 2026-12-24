#!/bin/bash
set -euo pipefail
umask 077
cd "$AI_HOME"
base="$PWD"
port=${ASR_PORT:-9933}
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port>65535 )); then echo "无效端口"; exit 2; fi
model=Qwen3-ASR-0.6B-6bit
dir="${AI_ASR_DIR:-$base/models/$model}"
if [[ ! -r "$dir/model.safetensors" ]]; then echo "未找到外置盘中的 $model"; exit 1; fi
cd "$base/runtime/omni/server"
echo "SGLang-Omni MLX · $model   http://127.0.0.1:$port/v1"
echo "看到 serving 后即可使用，按 Ctrl+C 停止。"
exec ./qwen3_asr_server --host 127.0.0.1 --port "$port" --model-path "$dir" --model-name "$model"
