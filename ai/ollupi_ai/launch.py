"""Build backend arguments, acquire cache leases and exec the selected process."""

import os
import re
import shlex
import shutil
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
    LORA,
    LORA_SPLASH,
    MAIN,
    MEDIA,
    OMNI,
    PR1419,
    PROFILES,
    ROOT,
    SPEECH,
    SPEECH_NAME,
    SWIFT,
    V6,
    V6_ENV,
    V6_NAME,
    V6_RUNTIME,
    VISION,
)


def describe(key, args, selected=None, env=None):
    env = env or {}
    if key.startswith("lora-"):
        print(f"模型  {CHAT_NAME} · 实验版 Splash 1.9.1 + PR #1419")
        print(f"权重  {selected or MAIN}  （共 2 个分片）")
        mode = key[5:]
        print(
            f"模式  {mode} · {args[0] if args else '128K'} · {PROFILES[mode][2] or '自动预算'} · DFlash2"
        )
        print(f"视觉  {VISION}\n适配器  {LORA_SPLASH}  （强度 1.8）")
    if key in PROFILES or key in ("lora", "dual"):
        name, target = (V6_NAME, V6) if key == "performance" else (CHAT_NAME, MAIN)
        if selected is not None:
            target = selected
        print(f"模型  {name}")
        print(f"权重  {target}  （共 2 个分片）")
        if key == "lora":
            print(f"模式  llama.cpp · 64K · LoRA 系数 1.8\n适配器  {LORA}")
        else:
            title, ctx, limit, vision, _ = PROFILES["low" if key == "dual" else key]
            ctx = "128K" if key == "dual" else (args[0] if args else ctx)
            print(f"模式  {key} · {title} · {ctx} · {limit or '自动预算'}")
            print(f"草稿  {DRAFT.name}")
            if vision:
                print(f"视觉  {VISION}")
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


def chat_command(key, args):
    target = V6 if key == "performance" else MAIN
    require(target)
    require(target.with_name(target.name.replace("00001-of", "00002-of")))
    if key == "lora":
        require(LORA)
        return [
            shutil.which("llama-server") or "/opt/homebrew/bin/llama-server",
            "-m",
            MAIN,
            "--alias",
            "qwen4",
            "--lora-scaled",
            str(LORA) + ":1.8",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "-ot",
            "per_layer_token_embd=CPU",
            "-ngl",
            "99",
            "-c",
            "65536",
            "-b",
            "512",
            "-ub",
            "128",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--no-reasoning-preserve",
            "--metrics",
            "-np",
            "1",
            "-t",
            "8",
            "--host",
            HOST,
            "--port",
            CHAT,
        ]
    require(DRAFT / "model.safetensors")
    require(DRAFT / "config.json")
    if key == "dual":
        require(ROOT / "runtime/omni/server/qwen3_asr_server")
        return [sys.executable, "-Bu", ADAPTERS / "dual.py", "low"]
    with_lora = key.startswith("lora-")
    if with_lora:
        require(LORA_SPLASH)
        key = key[5:]
    _, default, limit, vision, idle = PROFILES[key]
    ctx = args[0] if args else default
    if not re.fullmatch(r"[1-9][0-9]*[KkMm]?", ctx):
        raise ValueError("上下文长度应为正整数，可加 K 或 M。")
    if vision:
        require(VISION)
    if key in ("vision", "text", "low"):
        return ["/bin/bash", ADAPTERS / "qwen4.sh", key, ctx]
    if target == V6:
        launcher = V6_RUNTIME / "install/launcher.py"
        require(launcher)
        require(V6_RUNTIME / "engine/splash")
        engine = [V6_RUNTIME / "python/bin/python3", "-s", "-u", launcher]
    else:
        engine = [PR1419 if with_lora else Path.home() / ".local/bin/splash"]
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
    if with_lora:
        cmd += ["--lora", LORA_SPLASH]
    if limit:
        cmd += ["--max-memory", limit]
    if idle:
        cmd += ["--idle-release", idle]
    return cmd + ["--max-concurrent-requests", "1", "--max-context", ctx]


def cached_command(key, cmd, chat, dry):
    env = dict(V6_ENV) if key == "performance" else {"AI_HOME": str(ROOT)}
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
        target = ssd.select(CACHE, "qwen4-v6" if key == "performance" else "qwen4", dry)
        if key == "lora":
            cmd[cmd.index("-m") + 1] = str(target)
        elif "--model-dir" in cmd:
            cmd[cmd.index("--model-dir") + 1] = str(target)
        else:
            env["AI_CHAT_GGUF"] = str(target)
    if key in ("dual", "asr", "swift", "transcribe"):
        env["AI_ASR_DIR"] = str(ssd.select(CACHE, "qwen3-asr", dry))
    if key in MEDIA:
        group = {"image": "qwen-image", "video": "wan", "h3": "fasth3"}[key]
        env["AI_H3_DIR" if key == "h3" else "AI_DRAW_DIR"] = str(ssd.select(CACHE, group, dry))
    return target, env


def launch(key, args, dry):
    experimental = key in ("lora-performance", "lora-balanced")
    if key not in KEYS and not experimental:
        raise ValueError("未知选项，请用 list 查看可用命令。")
    if len(args) > 1 or (
        args and not experimental and key not in (*PROFILES, *MEDIA, "transcribe")
    ):
        raise ValueError("参数不正确，请用 --help 查看用法。")
    chat = experimental or key in PROFILES or key in ("dual", "lora")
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
    if not os.access(cmd[0], os.X_OK):
        raise ValueError(f"找不到可执行入口  {cmd[0]}")
    if dry:
        selected, env = cached_command(key, cmd, chat, True)
        describe(key, args, selected, env)
        print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd))
        return
    if chat or key in MEDIA or key in ("asr", "swift"):
        port = OMNI if key == "asr" else SWIFT if key == "swift" else CHAT
        pid = check_port(port)
        if pid:
            if key == "performance":
                ctx = args[0] if args else PROFILES[key][1]
                if running_performance(pid, port, ctx):
                    print(f"已在运行  {V6_NAME} · {ctx} · PID {pid}")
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
    if key == "performance":
        print("自动内存预算 · DFlash2 · NVFP4 KV · 无外挂 LoRA")
    if key == "lora-performance":
        print("如内存不足，可运行 ai qwen4-lora balanced。")
    sys.stdout.flush()
    if key == "performance":
        os.chdir(V6_RUNTIME)
        inherited = {
            k: os.environ[k]
            for k in ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH")
            if k in os.environ
        }
        return os.execve(cmd[0], cmd, {**inherited, **env})
    os.chdir(ROOT)
    os.execve(cmd[0], cmd, {**os.environ, **env})
