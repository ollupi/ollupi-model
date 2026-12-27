"""The ai command and interactive menu."""

import json
import os
import subprocess
import sys

from . import cache as ssd
from . import layout, learning
from .launch import launch
from .services import check_port, status
from .settings import (
    CACHE,
    CHAT,
    CHAT_NAME,
    GENERATORS,
    GROUPS,
    HOST,
    KEYS,
    MODELS,
    PROFILES,
    ROOT,
    SPEECH_NAME,
    V6_AUTO,
    V6_LOCAL,
    V6_MODES,
    V6_NAME,
    V6_VERSION,
    prepare_v6,
)


def list_models():
    print("用法  ai [--dry-run] 模型名 [模式] [参数]")
    print(f"本机数据  {ssd.LOCAL_HOME}")
    print(f"模型原件  {ROOT}  （ai init 或 AI_HOME）")
    print("ai install  安装 Splash 和 Qwen4 v6（约 35 GiB）  ·  --source 指定原件目录")
    print("ai install splash  单独安装引擎    ai download qwen4-v6  单独下载模型")
    print("ai init [模型原件目录]  保存模型盘路径并创建本机目录")
    print("示例  ai qwen4 performance")
    print()
    print(f"  ai qwen4 [模式] [长度]         默认 vision · {CHAT_NAME}")
    print(f"  ai qwen4 performance          {V6_NAME} · 正式版 Splash {V6_VERSION}")
    print(f"  ai qwen3-asr [omni|swift]     {SPEECH_NAME}，默认 omni")
    print("  ai qwen3-asr transcribe 文件  本地音频转文字")
    for name, (_, title, _) in GENERATORS.items():
        print(f'  ai {name:<12} "提示词"       {title}')
    print()
    print("Qwen4 模式   ai qwen4 performance 128K")
    for key, desc in GROUPS[0][1].items():
        print(f"  {key:<12} {desc}")
    print("  dual         Qwen4 文本 128K + Qwen3-ASR   14G")
    print(q2_info())
    print("ai status  查看状态与性能    ai status --watch 或 -w  每秒刷新生成速度")
    print("ai stop  停止聊天服务    ai stop --help  查看语音服务停止命令")
    print("ai learning [on|off]  查看或切换投机解码学习持久化")
    print("ai cache  查看多模型缓存    ai cache help  用法")
    if V6_LOCAL:
        print("v6 各档共用自动缓存。切换档位前用 ai stop 停止旧服务。")
    print("ai check  检查权重    Ctrl+C  退出监控或停止当前前台服务")


def resolve(args):
    model, *params = args
    if model == "qwen4":
        mode = params[0] if params else "vision"
        if mode not in PROFILES and mode != "dual":
            raise ValueError("未知 Qwen4 模式。运行 ai list 查看可用模式。")
        return mode, params[1:]
    if model == "qwen3-asr":
        mode = params[0] if params else "omni"
        if mode not in ("omni", "swift", "transcribe"):
            raise ValueError("可用语音模式为 omni、swift、transcribe。")
        if mode == "transcribe" and len(params) != 2:
            raise ValueError("用法  ai qwen3-asr transcribe 音频路径")
        return ("asr" if mode == "omni" else mode), params[1:]
    if model in GENERATORS:
        if len(params) != 1 or not params[0].strip():
            raise ValueError(f'用法  ai {model} "提示词"')
        return GENERATORS[model][0], params
    if model in ("qwen4-q2", "qwen4-q2.litertlm"):
        raise ValueError(q2_info())
    # Keep the original single-word shortcuts working.
    if model not in KEYS:
        raise ValueError("未知选项，请用 ai list 查看可用命令。")
    return model, params


def q2_info():
    try:
        _, name, size, _ = json.loads((ROOT / "runtime/qwen4-q2/manifest.json").read_text())[0]
        size = int(size)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return "Qwen4 Q2 未配置"
    model = MODELS / "qwen4-q2" / name
    if model.exists() and model.stat().st_size == size:
        return "Qwen4 Q2 文件已到位，尚未配置 LiteRT 服务。"
    offsets = model.with_suffix(".offsets")
    block = 16 * 1024**2
    done = 0
    if offsets.exists() and model.with_suffix(".partial").exists():
        done = sum(
            min(block, size - int(s))
            for s in set(offsets.read_text().split())
            if s.isdigit() and int(s) < size
        )
    return f"Qwen4 Q2 未就绪  {done / 1e9:.2f} / {size / 1e9:.2f} GB  ·  未启用"


def menu():
    print(f"\n本地模型   {ROOT}")
    status(performance=False)
    for label, group in GROUPS:
        print(f"── {label} ──")
        for key, desc in group.items():
            print(f"  {KEYS.index(key) + 1:2}  {key:<12} {desc}")
    print(q2_info())
    print("  C  检查文件    S  刷新状态    stop  停止聊天服务    0  退出    Ctrl+C  停止前台服务")


def check_files():
    print(q2_info())
    for key, model in CACHE.items():
        if ssd.location(model) == "full":
            print(key, "内置分片齐全")
            continue
        missing = [
            n
            for n in model.members
            if not model.original(n).is_file() or not model.original(n).stat().st_size
        ]
        print(key, f"缺少 {len(missing)} 个文件" if missing else "文件齐全")
    # Some installations also provide a detailed download progress report.
    report = ROOT / "查看进度.command"
    if report.is_file() and os.access(report, os.X_OK):
        return subprocess.call([report])
    return 0


def run(args):
    os.umask(0o077)
    dry = args[:1] == ["--dry-run"]
    if dry:
        args = args[1:]
    if (
        not args
        or args[0] in ("-h", "--help", "help", "list")
        or (args[0] not in ("cache", "stop") and args[1:2] in (["--help"], ["-h"]))
    ):
        list_models()
        return
    if args == ["--version"]:
        from importlib.metadata import PackageNotFoundError, version

        try:
            print("ollupi-ai", version("ollupi-ai"))
        except PackageNotFoundError:
            print("ollupi-ai (source)")
        return
    if args[0] == "learning":
        return learning.command(args[1:], dry, V6_VERSION, V6_AUTO)
    if args[0] in ("install", "download"):
        from . import download

        return download.command(args, dry)
    if args[0] == "init":
        return layout.initialize(args[1:], dry)
    layout.check_source(ROOT)
    if args == ["menu"]:
        args = []
    while not args:
        menu()
        value = input("请选择编号或选项名  ").strip().lower()
        if value in ("0", "q", "quit", "exit"):
            return
        if value in ("s", "status", ""):
            continue
        if value in ("c", "check"):
            check_files()
            input("按回车返回菜单 ")
            continue
        if value == "stop":
            args = ["stop"]
        elif value in KEYS:
            args = [value]
        elif value in map(str, range(1, len(KEYS) + 1)):
            args = [KEYS[int(value) - 1]]
        else:
            print("请输入菜单中的编号或选项名。")
    if args[0] == "stop":
        from .stop import stop

        stop(args[1:], dry)
    elif args[0] == "cache":
        ssd.command(CACHE, args[1:], dry, prepare_v6=prepare_v6)
    elif args == ["status"]:
        status()
    elif args in (["status", "--watch"], ["status", "-w"]):
        from .monitor import monitor

        check_port(CHAT)
        monitor(HOST, CHAT, check_port, watch=True)
    elif args[0] == "status":
        raise ValueError("用法  ai status [--watch | -w]")
    elif args == ["check"]:
        return check_files()
    else:
        key, params = resolve(args)
        if not (key in V6_MODES and V6_LOCAL) and not MODELS.is_dir():
            raise ValueError(f"找不到 {MODELS}，请检查挂载或设置 AI_HOME。")
        launch(key, params, dry)


def main():
    try:
        return run(sys.argv[1:])
    except (EOFError, KeyboardInterrupt):
        print()
        return 130
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"未完成  {error}", file=sys.stderr)
        return 1
