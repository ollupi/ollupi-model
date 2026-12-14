#!/bin/bash
set -eu
if lsof -nP -iTCP:9931 -sTCP:LISTEN >/dev/null; then
  echo "端口 9931 已被占用，请先停止占用该端口的服务。" >&2
  exit 1
fi
exec llama-server \
 -m "$HOME/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
 --alias qwen4 --lora-scaled "$HOME/models/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-LoRA.gguf:1.8" \
 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -ngl 99 \
 -c 65536 -b 512 -ub 128 --cache-type-k q8_0 --cache-type-v q8_0 \
 --no-reasoning-preserve --metrics -np 1 -t 8 --port 9931
