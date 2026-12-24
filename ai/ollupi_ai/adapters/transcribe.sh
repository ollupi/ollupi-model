#!/bin/bash
set -euo pipefail
adapters=$(cd "$(dirname "$0")" && pwd)
cd "$AI_HOME"
umask 077
file=$(osascript -e 'POSIX path of (choose file with prompt "选择本地语音文件（WAV、M4A、MP3、AIFF 等）")') || exit 0
dest="outputs/asr-$(date +%Y%m%d-%H%M%S)-$$.txt"
echo '正在使用 Qwen3-ASR 本地转写…'
if caffeinate -i /bin/bash "$adapters/asr.sh" "$file" > "$dest"; then
  cat "$dest"
  echo "已保存 $PWD/$dest"
  open "$dest"
else
  [[ -s "$dest" ]] || rm -f "$dest"
  echo "转写失败，请检查音频文件。" >&2
  exit 1
fi
