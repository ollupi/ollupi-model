#!/bin/bash
set -euo pipefail
if [[ $# != 1 || "$1" == --help || "$1" == -h ]]; then
 echo '用法  ai qwen3-asr transcribe "/路径/语音.m4a"    转写为文字并打印到终端'
 [[ $# == 1 ]] && exit 0
 exit 2
fi
audio=$1
case "$audio" in /*) ;; *) audio="$PWD/$audio";; esac
[[ -f "$audio" && -r "$audio" ]] || { echo "无法读取音频 $audio" >&2;exit 1; }
cd "$AI_HOME"
dir="${AI_ASR_DIR:-$AI_HOME/models/Qwen3-ASR-0.6B-6bit}"
[[ -s "$dir/model.safetensors" ]] || { echo "未找到 ASR 权重" >&2;exit 1; }
export HF_HUB_OFFLINE=1 HF_HOME="$AI_HOME/cache/asr"
cd "$AI_HOME/runtime/asr"
exec ./transcribe "$dir" "$audio"
