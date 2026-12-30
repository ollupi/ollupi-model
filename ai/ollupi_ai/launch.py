"""Build backend arguments, acquire cache leases and exec the selected process."""

import os
import re
import shlex
import sys
from pathlib import Path

from . import cache as ssd
from .services import chat_weights, check_port, loading_pid, running_performance
from .settings import (
    ADAPTERS,
    CACHE,
    CHAT,
    CHAT_NAME,
    DRAFT,
    GENERATORS,
    HOST,
    KEYS,
    MAIN,
    MAIN_RUNTIME,
    MEDIA,
    OMNI,
    PROFILES,
    ROOT,
    SPEECH,
    SPEECH_NAME,
    SWIFT,
    V6,
    V6_AUTO,
    V6_DISK_GIB,
    V6_ENV,
    V6_KV,
    V6_LOCAL,
    V6_MODES,
    V6_NAME,
    V6_ENGINE,
    VISION,
    chat_extras,
    prepare_v6,
)


def describe(key, args, selected=None, env=None):
    env = env or {}
    if key in PROFILES or key == "dual":
        name, target = (V6_NAME, V6) if key in V6_MODES else (CHAT_NAME, MAIN)
        if selected is not None:
            target = selected
        print(f"模型  {name}")
        print(f"权重  {target}  （共 2 个分片）")
        title, ctx, limit, vision, _ = PROFILES["low" if key == "dual" else key]
        ctx = "128K" if key == "dual" else (args[0] if args else ctx)
        print(f"模式  {key} · {title} · {ctx} · {limit or '自动预算'}")
        draft, projector = chat_extras(target)
        print(f"草稿  {draft}")
        if vision:
            print(f"视觉  {projector}")
    if key in ("dual", "asr", "swift", "transcribe"):
        engine = "Swift" if key in ("swift", "transcribe") else "SGLang-Omni"
        speech = Path(env.get("AI_ASR_DIR", SPEECH.parent)) / SPEECH.name
        print(
            f"语音  {SPEECH_NAME} · {engine}\n权重  {speech}",
            file=sys.stderr if key == "transcribe" else sys.stdout,
        )
    for mode, title, weight in GENERATORS.values():
        if mode == key:
            path = (
                Path(env["AI_H3_DIR"]) / Path(weight).relative_to("mmh3")
                if key == "h3"
                else Path(env["AI_DRAW_DIR"]) / weight
            )
            print(f"模型  {title}\n权重  {path}")


def require(file):
    if not file.is_file() or not os.access(file, os.R_OK) or not file.stat().st_size:
        raise ValueError(f"文件缺失或不可读  {file}")


def splash_engine(runtime, *, pending=False):
    launcher = runtime / "install/launcher.py"
    if not pending:
        require(launcher)
        require(runtime / "engine/splash")
    return [runtime / "python/bin/python3", "-s", "-u", launcher]


def standard_engine():
    if override := os.environ.get("SPLASH_BIN"):
        return [override]
    legacy = Path.home() / ".local/bin/splash"
    if legacy.is_file() and os.access(legacy, os.X_OK):
        return [legacy]
    return splash_engine(MAIN_RUNTIME)


def chat_command(key, args):
    v6 = key in V6_MODES
    target = V6 if v6 else MAIN
    # A local v6 install checks the entire group in select(), including offline hits.
    if not (v6 and V6_LOCAL):
        for shard in ssd.shards(target):
            require(shard)
        require(DRAFT / "model.safetensors")
        require(DRAFT / "config.json")
    if key == "dual":
        require(ROOT / "runtime/omni/server/qwen3_asr_server")
        return [sys.executable, "-Bu", ADAPTERS / "dual.py", "low"]
    _, default, limit, vision, idle = PROFILES[key]
    ctx = args[0] if args else default
    if not re.fullmatch(r"[1-9][0-9]*[KkMm]?", ctx):
        raise ValueError("上下文长度应为正整数，可加 K 或 M。")
    if vision and not (v6 and V6_LOCAL):
        require(VISION)
    if key in ("vision", "text", "low"):
        return ["/bin/bash", ADAPTERS / "qwen4.sh", key, ctx]
    if v6:
        engine = splash_engine(V6_ENGINE, pending=V6_AUTO and not V6_ENGINE.exists())
    else:
        engine = standard_engine()
    cmd = [
        *engine,
        "serve",
        "--model",
        "local/qwen4",
        "--model-dir",
        target,
        "--draft-model",
        DRAFT,
    ]
    cmd += ["--mmproj", VISION] if vision else ["--language-only"]
    cmd += [
        "--offline",
        "--served-model-name",
        "qwen4",
        "--host",
        HOST,
        "--port",
        CHAT,
        "--kv-format",
        "nvfp4",
    ]
    if v6 and V6_LOCAL:
        cmd += ["--persistent-cache", "--cache-dir", V6_KV, "--max-cache-disk", f"{V6_DISK_GIB}G"]
    if limit:
        cmd += ["--max-memory", limit]
    if idle:
        cmd += ["--idle-release", idle]
    return cmd + ["--max-concurrent-requests", "1", "--max-context", ctx]


def cached_command(key, cmd, chat, dry):
    env = dict(V6_ENV) if key in V6_MODES else {"AI_HOME": str(ROOT)}
    if key in ("swift", "asr", "dual", "transcribe", *MEDIA):
        env.update(
            HF_HUB_OFFLINE="1",
            HF_HOME=str(ROOT / "cache/asr"),
            XDG_CACHE_HOME=str(ROOT / "cache"),
            HF_HUB_CACHE=str(ROOT / "models/huggingface/hub"),
        )
        if (ROOT / "tmp").is_dir():
            env["TMPDIR"] = str(ROOT / "tmp")
    if key == "h3":
        env.update(HF_HOME=str(ROOT / "cache/h3/hf"), H3ROOT=str(ROOT / "runtime/h3"))
    target = None
    if chat:
        # Bundled Splash 1.9.x predates the Qwen4 family defaults. Set the
        # server fallbacks here so clients can still override either field.
        if key in V6_MODES or not os.environ.get("SPLASH_REASONING_EFFORT"):
            env["SPLASH_DEFAULT_REASONING_EFFORT"] = os.getenv("SPLASH_DEFAULT_REASONING_EFFORT", "high")
        env["SPLASH_THINKING_TOKEN_BUDGET"] = os.getenv("SPLASH_THINKING_TOKEN_BUDGET", "4096")
        target = ssd.select(CACHE, "qwen4-v6" if key in V6_MODES else "qwen4", dry)
        if "--model-dir" in cmd:
            cmd[cmd.index("--model-dir") + 1] = str(target)
            if key in V6_MODES:
                draft, projector = chat_extras(target)
                cmd[cmd.index("--draft-model") + 1] = str(draft)
                cmd[cmd.index("--mmproj") + 1] = str(projector)
        else:
            env["AI_CHAT_GGUF"] = str(target)
    if key in ("dual", "asr", "swift", "transcribe"):
        env["AI_ASR_DIR"] = str(ssd.select(CACHE, "qwen3-asr", dry))
    if key in MEDIA:
        group = {"image": "qwen-image", "video": "wan", "h3": "fasth3"}[key]
        env["AI_H3_DIR" if key == "h3" else "AI_DRAW_DIR"] = str(ssd.select(CACHE, group, dry))
    return target, env


def launch(key, args, dry):
    if key not in KEYS:
        raise ValueError("未知选项，请用 ai list 查看可用命令。")
    if len(args) > 1 or (args and key not in (*PROFILES, *MEDIA, "transcribe")):
        raise ValueError("参数不正确，请用 --help 查看用法。")
    chat = key in PROFILES or key == "dual"
    if key in ("dual", "asr", "swift", "transcribe"):
        require(SPEECH)
    if chat:
        cmd = chat_command(key, args)
    elif key == "asr":
        require(ROOT / "runtime/omni/server/qwen3_asr_server")
        cmd = ["/bin/bash", ADAPTERS / "omni-asr.sh"]
    elif key == "swift":
        require(ROOT / "runtime/dual/asr-worker")
        cmd = [sys.executable, "-Bu", ADAPTERS / "swift.py"]
    elif key == "transcribe":
        require(ROOT / "runtime/asr/transcribe")
        cmd = ["/bin/bash", ADAPTERS / "transcribe.sh"]
        if args:
            audio = Path(args[0]).expanduser().resolve()
            require(audio)
            cmd = ["/bin/bash", ADAPTERS / "asr.sh", audio]
    elif key == "h3":
        require(ROOT / "bin/mmh3")
        cmd = [sys.executable, "-B", ADAPTERS / "fasth3.py", *args]
    else:
        require(ROOT / "bin/draw-things-cli")
        cmd = ["/bin/bash", ADAPTERS / "create.sh", key, *args]
    cmd = list(map(str, cmd))
    pending = key in V6_MODES and V6_AUTO and not V6_ENGINE.exists()
    if not pending and not os.access(cmd[0], os.X_OK):
        raise ValueError(f"找不到可执行入口  {cmd[0]}")
    if dry:
        if key in V6_MODES:
            prepare_v6(dry=True)
        selected, env = cached_command(key, cmd, chat, True)
        describe(key, args, selected, env)
        print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd))
        return
    if chat or key in MEDIA or key in ("asr", "swift"):
        port = OMNI if key == "asr" else SWIFT if key == "swift" else CHAT
        pid = check_port(port)
        if pid:
            if key in V6_MODES:
                ctx = args[0] if args else PROFILES[key][1]
                if running_performance(pid, port, ctx, key):
                    print(f"已在运行  {V6_NAME} · {key} · {PROFILES[key][2]} · {ctx} · PID {pid}")
                    chat_weights(pid)
                    print(f"本机接口  http://{HOST}:{port}/v1    模型名  qwen4")
                    return
                raise ValueError(
                    f"端口 {port} 已被 PID {pid} 占用，未确认是相同配置的就绪服务。请用 ai status 查看。"
                )
            raise ValueError(f"端口 {port} 已被 PID {pid} 占用。请先在原窗口按 Ctrl+C 停止服务。")
        if (chat or key in MEDIA) and loading_pid():
            raise ValueError("Splash 正在启动或释放资源，请稍后重试。")
    if key in MEDIA:
        (ROOT / "outputs").mkdir(exist_ok=True)
        if not args:
            cmd.append(input("输入提示词，直接按回车使用示例。\n"))
        if key == "h3":
            (ROOT / "tmp/h3").mkdir(parents=True, exist_ok=True)
    if key == "transcribe" and not args:
        (ROOT / "outputs").mkdir(exist_ok=True)
    if key in V6_MODES:
        prepare_v6(dry=False)
    selected, env = cached_command(key, cmd, chat, False)
    if chat or key in MEDIA or key in ("asr", "swift"):
        pid = check_port(port)
        if pid:
            print(f"准备缓存期间端口 {port} 已由 PID {pid} 使用，不重复启动。")
            return
    describe(key, args, selected, env)
    if chat or key in ("asr", "swift"):
        stop_cmd = "ai stop" if chat else f"ai stop {key}"
        default_port = "9931" if chat else "9933" if key == "asr" else "9932"
        if port != default_port:
            variable = "PORT" if chat else "ASR_PORT"
            stop_cmd = f"{variable}={port} {stop_cmd}"
        print(f"本机接口  http://{HOST}:{port}/v1    按 Ctrl+C 停止，或在另一终端运行 {stop_cmd}")
    if key in V6_MODES:
        print(f"Metal 上限 {PROFILES[key][2]} · DFlash2 · NVFP4 KV")
        if "SPLASH_LEARNING_DIR" in V6_ENV:
            path = Path(V6_ENV["SPLASH_LEARNING_DIR"])
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            print(f"投机解码学习  {path}")
        if V6_LOCAL:
            V6_KV.mkdir(mode=0o700, parents=True, exist_ok=True)
            print(f"KV / 历史状态  {V6_KV} · 上限 {V6_DISK_GIB} GiB")
    sys.stdout.flush()
    if key in V6_MODES:
        os.chdir(V6_ENGINE)
        inherited = {
            k: os.environ[k]
            for k in ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH")
            if k in os.environ
        }
        return os.execve(cmd[0], cmd, {**inherited, **env})
    os.chdir(ROOT)
    os.execve(cmd[0], cmd, {**os.environ, **env})
