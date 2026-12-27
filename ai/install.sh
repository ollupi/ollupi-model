#!/bin/sh
# Install the CLI, Splash and the pinned Qwen4 v6 bundle.
set -eu
umask 077
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
base="$HOME/.local/share/ollupi-ai"
entry="$HOME/.local/bin/ai"
target="$base/venv/bin/ai"
usage() {
    echo '用法  ./install.sh [--dry-run | --cli-only] [模型原件目录]'
    echo '默认安装 ai、Splash 和 Qwen4 v6（约 35 GiB）。已有文件会校验后复用。'
}
mode=install
case "${1-}" in
    --help|-h) usage; exit 0 ;;
    --cli-only) mode=init; shift ;;
    --dry-run) mode=preview; shift ;;
esac
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "${1#-}" != "$1" ]; }; then
    usage >&2
    exit 2
fi
if [ "$mode" != init ] && [ "$#" -eq 1 ]; then
    set -- --source "$1"
fi
if [ "$mode" = preview ]; then
    PYTHONPATH="$src" exec python3 -B -m ollupi_ai --dry-run install "$@"
fi
if [ -e "$entry" ] || [ -L "$entry" ]; then
    if [ ! -L "$entry" ] || [ "$(readlink "$entry")" != "$target" ]; then
        echo "已有其他 ai 命令，未覆盖  $entry" >&2
        exit 1
    fi
fi
if [ ! -x "$base/venv/bin/python" ]; then
    python3 -m venv "$base/venv"
fi
"$base/venv/bin/python" -m pip install --upgrade "$src"
mkdir -p "$HOME/.local/bin"
if [ ! -L "$entry" ]; then
    ln -s "$target" "$entry"
fi
"$entry" --version
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo '请将 export PATH="$HOME/.local/bin:$PATH" 加入 shell 配置' ;;
esac
exec "$entry" "$mode" "$@"
