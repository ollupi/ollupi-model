#!/bin/bash
# Foreground experiment, run in the patched Splash checkout. Never share an instance.
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: bash serve.sh PYTHON MODEL NEW_RUN_DIRECTORY" >&2
    exit 1
fi
test -x "$1" && test -x "$PWD/build/splash" && test -d "$2" || exit 1
mkdir "$3"
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 SPLASH_DATA_DIR="$3/data" Q8_MODE_FILE="$3/mode"
echo 0 > "$Q8_MODE_FILE"
echo $$ > "$3/pid"
exec "$1" -B -s -u -m server.server "$2" --model local/qwen4 --served-model-name qwen4 \
    --host 127.0.0.1 --port 19938 --binary "$PWD/build/splash" --max-concurrent-requests 1 \
    --max-context 131072 --kv-format nvfp4 --expert-memory 13G --idle-release 600 --verify-rows "${VERIFY:-auto}" \
    > "$3/server.log" 2>&1
